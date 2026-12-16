"""两份句对作业共用的数据读取、训练循环和验证逻辑。"""

import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import mkdtemp


HOMEWORK_DIR = Path(__file__).resolve().parent
COURSE_CODE = HOMEWORK_DIR.parent / "week8-文本匹配" / "code"
AFQMC_DIR = COURSE_CODE / "data" / "afqmc"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def training_parser(description, max_length):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", help="Hugging Face 模型 ID 或本地目录，默认使用中文 BERT")
    parser.add_argument("--train-file", type=Path, default=AFQMC_DIR / "train.jsonl")
    parser.add_argument("--validation-file", type=Path, default=AFQMC_DIR / "validation.jsonl")
    parser.add_argument("--epochs", type=positive_int, default=3)
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--max-length", type=positive_int, default=max_length)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--max-train-samples", type=positive_int, help="快速试跑时限制训练样本数")
    parser.add_argument("--max-validation-samples", type=positive_int, help="快速试跑时限制验证样本数")
    parser.add_argument("--output-dir", type=Path, default=HOMEWORK_DIR / "outputs",
                        help="每次训练在此目录下新建运行目录")
    return parser


def prepare_run(args):
    import torch
    from transformers import AutoTokenizer, set_seed

    sys.path.insert(0, str(COURSE_CODE))
    from common.model_paths import BERT_MODEL_DIR, resolve_model_path

    set_seed(args.seed)
    if args.model is None:
        try:
            args.model = str(resolve_model_path(
                extra_roots=[COURSE_CODE.parent / "models", HOMEWORK_DIR.parent / "models"],
            ))
        except FileNotFoundError:
            args.model = f"google-bert/{BERT_MODEL_DIR}"

    device = args.device
    if device == "auto":
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    return torch.device(device), tokenizer


def load_pairs(path, limit, seed):
    from common.data import load_jsonl

    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"{path} 没有样本")
    for index, row in enumerate(rows, 1):
        if row.get("label") not in (0, 1):
            raise ValueError(f"{path} 第 {index} 个样本的 label 应为 0 或 1")
        if not all(isinstance(row.get(key), str) for key in ("sentence1", "sentence2")):
            raise ValueError(f"{path} 第 {index} 个样本需提供 sentence1 和 sentence2 字符串")
    if limit is not None and limit < len(rows):
        return random.Random(seed).sample(rows, limit)
    return rows


def evaluate(model, loader, device, loss_and_scores, calibrate):
    import numpy as np
    import torch
    from common.metrics import binary_metrics
    from common.threshold import find_best_threshold

    model.eval()
    scores, labels = [], []
    with torch.inference_mode():
        for inputs, targets in loader:
            _, values = loss_and_scores(model, inputs.to(device), targets.to(device))
            scores.extend(values.cpu().tolist())
            labels.extend(targets.tolist())

    predictions = np.asarray(scores)
    if calibrate:
        # 与课程代码一致，在验证集的 101 个候选阈值中按加权 F1 选阈值。
        threshold = find_best_threshold(predictions, labels)
        metrics = binary_metrics(labels, predictions >= threshold)
        metrics["threshold"] = threshold
        return metrics
    return binary_metrics(labels, predictions)


def train(args, name, device, tokenizer, model, collate, loss_and_scores, *, calibrate=False):
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    train_rows = load_pairs(args.train_file, args.max_train_samples, args.seed)
    val_rows = load_pairs(args.validation_file, args.max_validation_samples, args.seed)
    train_loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_rows, batch_size=args.batch_size, collate_fn=collate)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{name}-", dir=args.output_dir.resolve()))
    checkpoint = run_dir / "best_model"
    print(f"{name} | 基模={args.model} | 设备={device} | 训练={len(train_rows)} | 验证={len(val_rows)}",
          flush=True)
    print(f"输出目录 = {run_dir}", flush=True)

    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = loss_and_scores(model, inputs.to(device), labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.detach().item() * len(labels)

        result = evaluate(model, val_loader, device, loss_and_scores, calibrate)
        result.update(epoch=epoch, train_loss=total_loss / len(train_rows))
        history.append(result)
        print(
            f"Epoch {epoch}/{args.epochs} | loss={result['train_loss']:.4f}"
            f" | Acc={result['accuracy']:.4f} | F1(weighted)={result['f1']:.4f}"
            f" | F1(正例)={result['f1_pos']:.4f}"
            + (f" | threshold={result['threshold']:.2f}" if calibrate else ""),
            flush=True,
        )
        # 以正例 F1 选择 checkpoint。并列时优先保留加权 F1 较高的轮次。
        ranking = (result["f1_pos"], result["f1"])
        if best is None or ranking > (best["f1_pos"], best["f1"]):
            best = result
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)

        report = {
            "config": vars(args),
            "train_count": len(train_rows),
            "validation_count": len(val_rows),
            "best": best,
            "history": history,
        }
        (run_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    print(f"最佳轮次 = {best['epoch']} | 模型 = {checkpoint}", flush=True)
