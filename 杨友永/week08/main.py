"""⑦ 入口：python main.py {overview,train,eval,match,llm,compare}"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "outputs"


def cmd_overview(_args) -> None:
    import data_overview
    data_overview.main()


def cmd_train(args) -> None:
    from train import TrainConfig, train
    train(args.kind, args.loss,
          TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr),
          limit=args.limit, device_str=args.device, tag=args.tag)


def cmd_eval(args) -> None:
    from evaluate import run
    run(kind=args.kind, split=args.split,
        ckpt=Path(args.ckpt) if args.ckpt else None, device_str=args.device)


def cmd_match(args) -> None:
    from evaluate import load_encoder, make_loader, score_batch
    from dataset import PairDataset

    model, tok, dev = load_encoder(args.kind, OUT / f"{args.kind}.pt")
    ds = PairDataset("validation", limit=1)
    ds.items = [ds.items[0].__class__(args.a, args.b, 1)]
    loader = make_loader(args.kind, ds, tok, 1)
    batch = next(iter(loader))
    score = float(score_batch(model, batch, dev, args.kind)[0])
    print(f"A: {args.a}\nB: {args.b}\n{args.kind} score: {score:+.4f}")


def cmd_llm(args) -> None:
    from llm_match import run
    run(split=args.split, limit=args.limit, device_str=args.device,
        batch_size=args.batch_size)


def cmd_compare(_args) -> None:
    """汇总 outputs/ 下所有实验结果。"""
    rows = []
    for path in sorted(OUT.glob("*.json")):
        if path.name in ("train_result.json",):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "auc" in data:                      # llm 结果
            rows.append((data["kind"], data.get("loss", "-"), data["auc"],
                         data.get("acc@best_thr", 0), data.get("seconds", 0), data["run_id"]))
        elif "best_val_auc" in data:
            rows.append((data["kind"], data.get("loss", "-"), data["best_val_auc"],
                         data["history"][-1].get("acc@best_thr", 0),
                         data["train_s"], data["run_id"]))
    if not rows:
        print("还没有结果")
        return
    rows.sort(key=lambda r: -r[2])
    print(f"{'结构':<9}{'损失':<9}{'AUC':>8}{'acc':>8}{'耗时(s)':>9}  run_id")
    for kind, loss, auc, acc, sec, rid in rows:
        print(f"{kind:<9}{loss:<9}{auc:>8.4f}{acc:>8.4f}{sec:>9.0f}  {rid}")


def parse_args() -> argparse.Namespace:
    from model import KINDS

    ap = argparse.ArgumentParser(description="LCQMC 文本匹配")
    ap.add_argument("--device", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("overview")

    p = sub.add_parser("train")
    p.add_argument("--kind", default="bi", choices=list(KINDS))
    p.add_argument("--loss", default="infonce", choices=["infonce", "cosine", "triplet", "bce"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", default="")

    p = sub.add_parser("eval")
    p.add_argument("--kind", default="bi", choices=list(KINDS))
    p.add_argument("--split", default="test", choices=["validation", "test", "train"])
    p.add_argument("--ckpt", default=None)

    p = sub.add_parser("match")
    p.add_argument("--kind", default="bi", choices=list(KINDS))
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)

    p = sub.add_parser("llm")
    p.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)

    sub.add_parser("compare")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    {"overview": cmd_overview, "train": cmd_train, "eval": cmd_eval,
     "match": cmd_match, "llm": cmd_llm, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
