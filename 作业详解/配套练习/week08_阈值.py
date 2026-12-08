r"""用法：D:\Miniconda3\envs\py312\python.exe -B "D:\AI Program\hub-uqEr\作业详解\配套练习\week08_阈值.py"
固定 quick 交叉编码器与验证集，查看判定阈值的代价。
"""
import argparse
from functools import partial
from pathlib import Path
import runpy

try:
    import numpy as np
    import torch
    import transformers
except ImportError as error:
    raise SystemExit(r"请用 D:\Miniconda3\envs\py312\python.exe 运行 week08_阈值.py") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, nargs="+", default=[0.44, 0.50, 0.60, 0.70])
    parser.add_argument("--fp-cost", type=float, default=5)
    args = parser.parse_args()
    if any(not 0 <= t <= 1 for t in args.threshold) or not np.isfinite(args.fp_cost) or args.fp_cost < 0:
        parser.error("阈值应在 [0,1] 内，误报成本应为非负有限数")
    person = Path(__file__).resolve().parents[2] / "林赫洋"
    homework = person / "week08/作业"
    ckpt = homework / "outputs/quick/CrossEncoder.pt"
    if not ckpt.is_file():
        raise SystemExit(f'先训练快速版：\nD:\\Miniconda3\\envs\\py312\\python.exe "{homework / "实验.py"}" --quick')
    exp = runpy.run_path(str(homework / "实验.py"))
    base = homework / "models" / exp["BACKBONE"]
    if not base.is_dir():
        base = person / "week06/作业/models" / exp["BACKBONE"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = exp["Matcher"](base, True).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["state_dict"])
    tok = exp["AutoTokenizer"].from_pretrained(base, local_files_only=True)
    _, val, _ = exp["load_splits"](False)
    loader = exp["DataLoader"](exp["tokenize_pairs"](val, tok), batch_size=exp["BATCH"],
                               collate_fn=partial(exp["make_batch"], tokenizer=tok, cross=True))
    scores = exp["predict"](model, loader, device, True)
    positive = np.array([r["label"] == 1 for r in val])
    print(f"quick 验证集 {len(val)} 对，真同义 {positive.sum()}；误报成本 {args.fp_cost:g}，漏报成本 1")
    print("阈值\t误报FP\t漏报FN\t召回率\t正例F1\t代价")
    for t in args.threshold:
        pred = scores >= t
        tp = (pred & positive).sum()
        fp = (pred & ~positive).sum()
        fn = (~pred & positive).sum()
        print(f"{t:.2f}\t{fp}\t{fn}\t{tp / positive.sum():.4f}\t"
              f"{2 * tp / (2 * tp + fp + fn):.4f}\t{fp * args.fp_cost + fn:g}")


if __name__ == "__main__":
    main()
