# -*- coding: utf-8 -*-
r"""用法：复制这一行就能跑（PowerShell）
D:\Miniconda3\envs\py312\python.exe "D:\AI Program\hub-uqEr\林赫洋\week08\作业\实验.py"
默认 --quick；末尾加 --full 跑课件包内全部 BQ 数据。
"""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

try:
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer
except ImportError as error:
    raise SystemExit(r"请用 D:\Miniconda3\envs\py312\python.exe 实验.py" + f"\n缺少依赖：{error}")

ROOT = Path(__file__).resolve().parent
BACKBONE = "roberta-l4-h256"
SEED, BATCH, MAX_TOKENS = 42, 32, 48


def load_splits(full):
    def read(filename):
        path = ROOT / "data" / filename
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def pair_key(row):
        return tuple(sorted((row["sentence1"].strip(), row["sentence2"].strip())))

    train, val, test = map(read, ("train_sample_10k.jsonl", "validation.jsonl", "test.jsonl"))
    held_out = {pair_key(row) for rows in (val, test) for row in rows}
    train = [row for row in train if pair_key(row) not in held_out]
    if full:
        return train, val, test

    def sample(rows, count):
        labels = [row["label"] for row in rows]
        return train_test_split(rows, train_size=count, stratify=labels, random_state=SEED)[0]

    return sample(train, 3000), sample(val, 1000), sample(test, 1000)


def tokenize_pairs(rows, tokenizer):
    # 各句先独立截断，再按模型需要组合；两路看到的原文 token 完全相同。
    def encode(field):
        return tokenizer([row[field] for row in rows], add_special_tokens=False,
                         truncation=True, max_length=MAX_TOKENS)["input_ids"]

    return list(zip(encode("sentence1"), encode("sentence2"), [row["label"] for row in rows]))


def make_batch(pairs, tokenizer, cross):
    left, right, labels = zip(*pairs)
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cross:
        ids = [[cls, *a, sep, *b, sep] for a, b in zip(left, right)]
        segments = [[0] * (len(a) + 2) + [1] * (len(b) + 1) for a, b in zip(left, right)]
    else:
        # 一次送入 2B 句以提高 GPU 利用率；不同句之间仍独立编码。
        ids = [[cls, *s, sep] for s in (*left, *right)]
        segments = None
    width = max(map(len, ids))

    def padded(values, pad):
        return torch.tensor([s + [pad] * (width - len(s)) for s in values])

    input_ids = padded(ids, tokenizer.pad_token_id)
    inputs = {"input_ids": input_ids, "attention_mask": input_ids.ne(tokenizer.pad_token_id)}
    if cross:
        inputs["token_type_ids"] = padded(segments, 0)
    return inputs, torch.tensor(labels)


class Matcher(nn.Module):
    def __init__(self, model_dir, cross):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_dir, local_files_only=True, add_pooling_layer=False)
        self.head = nn.Linear(self.encoder.config.hidden_size, 2) if cross else None

    def forward(self, inputs):
        hidden = self.encoder(**inputs, return_dict=True).last_hidden_state
        if self.head is not None:
            return self.head(hidden[:, 0])  # 整个句对的 [CLS] → 两类得分
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        left, right = F.normalize(pooled, dim=1).chunk(2)
        return (left * right).sum(dim=1)  # 单位向量点积 = 余弦相似度


@torch.inference_mode()
def predict(model, loader, device, cross):
    model.eval()
    scores = []
    for inputs, _ in loader:
        output = model({k: v.to(device) for k, v in inputs.items()})
        score = output.softmax(dim=1)[:, 1] if cross else output
        scores.extend(score.cpu().tolist())
    return np.array(scores)


def calibrate(labels, scores, cross):
    thresholds = np.linspace(0 if cross else -1, 1, 101)
    positive = scores[None, :] >= thresholds[:, None]
    hits = (positive & (labels == 1)).sum(axis=1)
    positive_f1 = 2 * hits / (positive.sum(axis=1) + labels.sum())
    return float(thresholds[positive_f1.argmax()])  # 同分取最小阈值


def run_method(name, data, model_dir, tokenizer, device, epochs, directory):
    start = perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    cross = name == "CrossEncoder"
    model = Matcher(model_dir, cross).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

    def loader(rows, shuffle=False):
        return DataLoader(rows, batch_size=BATCH, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(SEED),
                          collate_fn=lambda batch: make_batch(batch, tokenizer, cross))

    train, val, test = data
    train_batches = loader(train, shuffle=True)
    losses = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for inputs, labels in train_batches:
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model({k: v.to(device) for k, v in inputs.items()})
            if cross:
                loss = F.cross_entropy(output, labels)
            else:
                # 余弦嵌入损失：正对趋近 1，负对的余弦低于 0.3 就不再罚。
                loss = torch.where(labels == 1, 1 - output, F.relu(output - 0.3)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(labels)
        losses.append(total / len(train))
        print(f"{name} 第 {epoch+1}/{epochs} 轮，训练 loss={losses[-1]:.4f}", flush=True)

    val_scores = predict(model, loader(val), device, cross)
    threshold = calibrate(np.array([p[2] for p in val]), val_scores, cross)
    scores = predict(model, loader(test), device, cross)
    predicted = (scores >= threshold).astype(int)
    gold = [p[2] for p in test]
    record = dict(method=name, params=sum(p.numel() for p in model.parameters()),
                  acc=accuracy_score(gold, predicted), macro=f1_score(gold, predicted, average="macro"),
                  pos_f1=f1_score(gold, predicted), weighted=f1_score(gold, predicted, average="weighted"),
                  threshold=threshold, seconds=perf_counter()-start, losses=losses,
                  confusion=confusion_matrix(gold, predicted, labels=[0, 1]).tolist())
    torch.save({"method": name, "backbone": BACKBONE, "threshold": threshold,
                "max_tokens": MAX_TOKENS, "state_dict": model.state_dict()}, directory / f"{name}.pt")
    return record, scores, predicted


def main():
    parser = argparse.ArgumentParser(description="BQ 客服问句：双塔和交叉编码器同题对照")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="分层抽样，默认")
    modes.add_argument("--full", action="store_true", help="包内全量 BQ")
    full = parser.parse_args().full
    mode, epochs = ("full", 3) if full else ("quick", 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = ROOT / "models" / BACKBONE
    if not model_dir.is_dir():
        model_dir = ROOT.parents[1] / "week06" / "作业" / "models" / BACKBONE
    if not model_dir.is_dir():
        raise SystemExit(f"找不到本地预训练权重，请检查 {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    train, val, test = load_splits(full)
    counts = [len(rows) for rows in (train, val, test)]
    positives = [sum(r["label"] for r in rows) for rows in (train, val, test)]
    print(f"{mode} | {device} | 训练/验证/测试={counts} | 正例={positives} | seed={SEED}", flush=True)
    data = [tokenize_pairs(rows, tokenizer) for rows in (train, val, test)]
    directory = ROOT / "outputs" / mode
    directory.mkdir(parents=True, exist_ok=True)
    results, scores, predictions = [], [], []
    for name in ("BiEncoder", "CrossEncoder"):
        row, score, predicted = run_method(name, data, model_dir, tokenizer, device, epochs, directory)
        results.append(row)
        scores.append(score)
        predictions.append(predicted)

    differences = np.flatnonzero(predictions[0] != predictions[1])
    example = None
    if len(differences):
        i = int(differences[0])  # 按测试文件/固定抽样顺序取第一条分歧
        example = dict(test[i], scores=[float(s[i]) for s in scores],
                       predictions=[int(p[i]) for p in predictions])
        print(f"\n同一对问题：{test[i]['sentence1']} / {test[i]['sentence2']}")
        print(f"金标={test[i]['label']}（1=同义，0=不同义）")
        for row, score, pred in zip(results, scores, predictions):
            print(f"{row['method']} 分数={score[i]:.4f}，阈值={row['threshold']:.2f}，预测={pred[i]}")
    else:
        print("本次测试两路判定完全一致。")
    report = dict(mode=mode, counts=counts, positives=positives, seed=SEED, epochs=epochs,
                  device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                  results=results, disagreements=len(differences), example=example)
    (directory / "结果.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n方法\t参数量\t准确率\tMacro-F1\t正例F1\t加权F1\t阈值\t耗时(s)")
    for r in results:
        print(f"{r['method']}\t{r['params']:,}\t{r['acc']:.4f}\t{r['macro']:.4f}\t"
              f"{r['pos_f1']:.4f}\t{r['weighted']:.4f}\t{r['threshold']:.2f}\t{r['seconds']:.2f}")


if __name__ == "__main__":
    main()
