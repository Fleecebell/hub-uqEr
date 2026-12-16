"""LLM 文本匹配：Qwen2.5-0.5B-Instruct 零样本打分。

思路（verbalizer）：把两句话塞进 prompt，问「是否相同」，
取答案首 token 上「是 / 否」两个 token 的 logits 做二分类：

    score = P(是) / (P(是) + P(否))

不需要训练，直接测；这也是衡量「LLM 零样本能力」的基线。

    python llm_match.py --split validation --limit 2000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset import PairDataset
from device import Device

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "pretrain_models" / "Qwen2.5-0.5B-Instruct"
OUT = HERE / "outputs"

PROMPT = """请判断下面两句话是否表达相同的意思，只回答“是”或“否”。

句子1：{a}
句子2：{b}
回答："""

YES_TOKENS = ("是",)
NO_TOKENS = ("否", "不是")


def first_token_ids(tok, words: tuple[str, ...]) -> list[int]:
    """把每个词转成单 token id（多 token 的只取第一个）。"""
    ids = []
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        if enc:
            ids.append(enc[0])
    return ids


class LLMMatcher:
    def __init__(self, model_dir: Path = MODEL_DIR, dev: Device | None = None,
                 max_len: int = 512) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.dev = dev or Device.detect()
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # 必须左填充：右填充时 logits[:, -1] 取到的是 PAD 位置，不是答案位置
        self.tok.padding_side = "left"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_dir), local_files_only=True, dtype=torch.float32)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_dir), local_files_only=True, torch_dtype=torch.float32)
        self.model = self.model.to(self.dev.target).eval()

        self.yes_ids = first_token_ids(self.tok, YES_TOKENS)
        self.no_ids = first_token_ids(self.tok, NO_TOKENS)
        if not self.yes_ids or not self.no_ids:
            raise ValueError("找不到「是/否」对应的 token")

    def _build(self, a: str, b: str) -> str:
        text = PROMPT.format(a=a, b=b)
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True)
        return text

    @torch.no_grad()
    def score(self, pairs: list[tuple[str, str]], batch_size: int = 16,
              verbose: bool = True) -> np.ndarray:
        """返回每条句对的「相同」概率，范围 [0, 1]。"""
        scores: list[float] = []
        started = time.time()
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            texts = [self._build(a, b) for a, b in chunk]
            enc = self.tok(texts, padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt",
                           add_special_tokens=False)
            enc = {k: v.to(self.dev.target) for k, v in enc.items()}

            logits = self.model(**enc).logits[:, -1, :].float()     # 最后一个位置
            yes = torch.stack([logits[:, t] for t in self.yes_ids], -1).max(-1).values
            no = torch.stack([logits[:, t] for t in self.no_ids], -1).max(-1).values
            prob = F.softmax(torch.stack([yes, no], -1), dim=-1)[:, 0]
            scores.extend(prob.cpu().tolist())

            if verbose and (i // batch_size + 1) % 20 == 0:
                done = i + len(chunk)
                print(f"  {done}/{len(pairs)}  {time.time()-started:.0f}s")
        return np.array(scores)


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def run(split: str = "validation", limit: int | None = None,
        device_str: str | None = None, batch_size: int = 16) -> dict:
    dev = Device.detect(device_str)
    ds = PairDataset(split, limit=limit)
    pairs = [(p.sentence1, p.sentence2) for p in ds.items]
    labels = np.array([p.label for p in ds.items])

    print(f"[data] {split}: {len(pairs)} 条   {dev}")
    matcher = LLMMatcher(dev=dev)
    started = time.time()
    scores = matcher.score(pairs, batch_size=batch_size)
    elapsed = time.time() - started

    auc = roc_auc(scores, labels)
    best_acc = max(float(((scores > t) == (labels == 1)).mean())
                   for t in np.linspace(scores.min(), scores.max(), 200))
    print(f"\nLLM 零样本   AUC={auc:.4f}   acc@best_thr={best_acc:.4f}   "
          f"{elapsed:.0f}s（{len(pairs)/elapsed:.1f} 条/秒）")

    OUT.mkdir(parents=True, exist_ok=True)
    result = {"run_id": "llm_zeroshot", "kind": "llm", "loss": "none",
              "split": split, "n": len(pairs), "auc": round(auc, 4),
              "acc@best_thr": round(best_acc, 4),
              "seconds": round(elapsed, 1), "device": dev.describe()}
    (OUT / "llm_zeroshot.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    errors = []
    order = np.argsort(-scores)
    for i in order[:5]:
        if labels[i] == 0:
            errors.append({"score": round(float(scores[i]), 4),
                           "a": pairs[i][0], "b": pairs[i][1], "label": 0})
    if errors:
        print("\n最像正例的负例:")
        for e in errors[:3]:
            print(f"  {e['score']:.3f}  {e['a']}  ||  {e['b']}")
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(a.split, a.limit, a.device, a.batch_size)
