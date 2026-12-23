r"""
跨领域测试集评测：只看「检索层」的泛化能力，不需要模型 Key。

用法：
  python tests/run_eval.py              # 跑 20 题，打印分类统计
  python tests/run_eval.py --limit 5    # 先跑前 5 题
  python tests/run_eval.py --json      # 额外打印每题原始指标

它测什么（都不含领域知识，所以能反映泛化）：
  n                 返回条数
  distinct_domains  域名数
  term_coverage     标题/摘要命中 query 词的比例（相关性廉价代理）
  authority_ratio   gov/edu/期刊 占比（权威度）
  attempts          升了几轮（1=首轮合格，2=触发升级）
  poor              是否判定为「偏弱」

改前/改后各跑一次，对比 `poor 比例` 与 `平均词覆盖`，就能看出泛化有没有变强。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.rag import search_report  # noqa: E402

QUESTIONS = Path(__file__).resolve().parent / "questions.json"


def run_one(q: dict, top_k: int) -> dict:
    t0 = time.perf_counter()
    r = search_report(q["question"], top_k=top_k)
    ms = int((time.perf_counter() - t0) * 1000)
    info = ((r.get("data") or {}).get("quality") or {})
    attempts = (r.get("data") or {}).get("attempts") or []
    return {
        "id": q["id"], "type": q["type"], "question": q["question"], "expect": q["expect"],
        "ok": r.get("ok"), "error_type": r.get("error_type"), "ms": ms,
        "n": info.get("n", 0),
        "domains": info.get("distinct_domains", 0),
        "coverage": info.get("term_coverage", 0.0),
        "authority": info.get("authority_ratio", 0.0),
        "low_quality": info.get("low_quality_count", 0),
        "attempts": len(attempts),
        "queries": [x for a in attempts for x in a.get("queries", [])],
        "poor": (info.get("n", 0) < 2 or info.get("distinct_domains", 0) < 2
                 or info.get("term_coverage", 0) < 0.2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[:args.limit]

    rows = []
    for q in questions:
        row = run_one(q, args.top_k)
        rows.append(row)
        flag = "偏弱" if row["poor"] else "可用"
        print(f"{row['id']:<7}{row['type']:<10}{flag:<5} n={row['n']:<2} "
              f"dom={row['domains']:<2} cov={int(row['coverage']*100):>3}% "
              f"auth={int(row['authority']*100):>3}% tries={row['attempts']} {row['ms']:>5}ms  "
              f"{row['question'][:26]}")

    print("\n=== 分类汇总 ===")
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    print(f"{'类型':<10}{'题数':<5}{'偏弱':<6}{'平均条数':<9}{'平均域名':<9}{'平均词覆盖':<11}{'平均轮次'}")
    for t, rs in by.items():
        n = len(rs)
        print(f"{t:<10}{n:<5}{sum(1 for r in rs if r['poor']):<6}"
              f"{sum(r['n'] for r in rs)/n:<9.1f}{sum(r['domains'] for r in rs)/n:<9.1f}"
              f"{sum(r['coverage'] for r in rs)/n*100:<11.0f}{sum(r['attempts'] for r in rs)/n:.1f}")

    n = len(rows)
    poor = sum(1 for r in rows if r["poor"])
    print(f"\n总计 {n} 题：偏弱 {poor} 题（{poor/n*100:.0f}%），"
          f"平均词覆盖 {sum(r['coverage'] for r in rows)/n*100:.0f}%，"
          f"平均升轮 {sum(r['attempts'] for r in rows)/n:.1f}")

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    p = out / f"eval_{stamp}.json"
    try:
        p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n明细已保存：{p}")
    except Exception as e:
        print(f"\n⚠ 明细未能保存（{type(e).__name__}），指标已打印")

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
