"""① 数据总览：LCQMC 数据集的规模、分布与质量检查。

    python data_overview.py
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from dataset import DATA_DIR, SPLITS, PairDataset


def pct(xs: list[int], q: float) -> int:
    return sorted(xs)[max(0, int(len(xs) * q) - 1)]


def split_table() -> None:
    print("=== 数据规模 ===")
    print(f"{'split':<11}{'条数':>9}{'正例比例':>10}{'平均长度':>10}{'P95':>6}{'P99':>6}{'max':>6}")
    for split in SPLITS:
        try:
            ds = PairDataset(split)
        except FileNotFoundError:
            print(f"{split:<11}   缺失")
            continue
        lens = [len(p.sentence1) for p in ds.items] + [len(p.sentence2) for p in ds.items]
        pos = sum(p.label for p in ds.items) / len(ds.items)
        print(f"{split:<11}{len(ds):>9}{pos:>9.1%}{sum(lens)/len(lens):>10.1f}"
              f"{pct(lens,.95):>6}{pct(lens,.99):>6}{max(lens):>6}")


def quality() -> None:
    ds = PairDataset("train")
    items = ds.items
    dup = len(items) - len({(p.sentence1, p.sentence2) for p in items})
    identical = sum(p.sentence1 == p.sentence2 for p in items)
    empty = sum(not p.sentence1.strip() or not p.sentence2.strip() for p in items)
    print("\n=== 数据质量（train）===")
    print(f"重复句对      {dup}  ({dup/len(items):.2%})")
    print(f"完全相同句对  {identical}  ({identical/len(items):.2%})")
    print(f"空句子        {empty}")
    print(f"长度 > 64 的  {sum(len(p.sentence1) > 64 or len(p.sentence2) > 64 for p in items)}")


def hard_negative() -> None:
    """统计能构造出难负例的 anchor 比例。"""
    ds = PairDataset("train")
    stat: dict[str, dict[str, int]] = defaultdict(lambda: {"pos": 0, "neg": 0})
    for p in ds.items:
        stat[p.sentence1]["pos" if p.label == 1 else "neg"] += 1

    total = len(stat)
    both = sum(1 for v in stat.values() if v["pos"] and v["neg"])
    pos_pairs = sum(v["pos"] for v in stat.values())
    with_neg = sum(v["pos"] for v in stat.values() if v["neg"])

    print("\n=== 难负例可用性（train）===")
    print(f"不同 anchor            {total}")
    print(f"同时有正负例的 anchor   {both}  ({both/total:.1%})")
    print(f"正例对总数             {pos_pairs}")
    print(f"可配难负例的正例对      {with_neg}  ({with_neg/pos_pairs:.1%})")


def samples(n: int = 3) -> None:
    ds = PairDataset("train")
    print("\n=== 样例 ===")
    for label, name in [(1, "匹配"), (0, "不匹配")]:
        print(f"  label={label}（{name}）")
        shown = 0
        for p in ds.items:
            if p.label == label:
                print(f"    {p.sentence1}  ||  {p.sentence2}")
                shown += 1
                if shown == n:
                    break


def main() -> None:
    if not DATA_DIR.exists():
        raise SystemExit(f"数据目录不存在: {DATA_DIR}")
    split_table()
    quality()
    hard_negative()
    samples()


if __name__ == "__main__":
    main()
