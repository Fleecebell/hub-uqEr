"""
批量跑示例题，统计「每题用了几次搜索、是否达到 min_searches」。

用法：
    python run_all.py --list              # 看题目
    python run_all.py --ids q_gold,q_nvda # 跑指定几题
    python run_all.py --all               # 全部（会花钱，约 25 次搜索 ≈ 0.12 元）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from agent import OUTPUT_DIR, WebSearchAgent, load_examples, save_trajectory
from web_search import WebSearchError


def main() -> int:
    ap = argparse.ArgumentParser(description="批量跑示例题")
    ap.add_argument("--ids", default="", help="逗号分隔的题号")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-searches", type=int, default=8)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    examples = load_examples()
    if args.list:
        for e in examples:
            print(f"{e['id']:<24} 至少 {e.get('min_searches', 1)} 次搜索")
            print(f"  {e['query']}")
        return 0

    by_id = {e["id"]: e for e in examples}
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",") if x.strip()]
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise SystemExit(f"没有这些题号：{missing}\n可用：{', '.join(by_id)}")
        picked = [by_id[w] for w in wanted]
    elif args.all:
        picked = examples
    else:
        raise SystemExit("请指定 --ids 或 --all（先看 --list）")

    print(f"本次跑 {len(picked)} 题：{', '.join(e['id'] for e in picked)}\n")
    rows = []
    t_all = time.perf_counter()

    for e in picked:
        print("=" * 78)
        print(f"[{e['id']}] {e['query']}")
        agent = WebSearchAgent(max_steps=args.max_steps, max_searches=args.max_searches,
                               verbose=not args.quiet)
        try:
            result = agent.run(e["query"])
        except (WebSearchError, RuntimeError) as ex:
            print(f"  [失败] {ex}")
            rows.append({"id": e["id"], "ok": False, "error": str(ex)[:200]})
            continue

        met = result["searches"] >= e.get("min_searches", 1)
        rows.append({
            "id": e["id"], "ok": True, "searches": result["searches"],
            "fetches": result["fetches"], "rounds": result["n_rounds"],
            "elapsed_s": round(result["elapsed_ms"] / 1000, 1),
            "cost_yuan": result["cost_yuan"], "min_searches": e.get("min_searches", 1),
            "met": met,
        })
        print(f"  搜索 {result['searches']} 次 / 抓取 {result['fetches']} 次 / "
              f"{'达到' if met else '未达到'}至少 {e.get('min_searches', 1)} 次")
        save_trajectory(result)

    ok_rows = [r for r in rows if r.get("ok")]
    total_searches = sum(r["searches"] for r in ok_rows)
    total_cost = sum(r["cost_yuan"] for r in ok_rows)

    print("\n" + "=" * 78)
    print("汇总")
    print(f"{'题号':<24}{'搜索':>4}{'抓取':>4}{'轮数':>4}{'用时s':>7}{'达到':>6}")
    for r in rows:
        if not r.get("ok"):
            print(f"{r['id']:<24} 失败：{r.get('error', '')[:40]}")
            continue
        print(f"{r['id']:<24}{r['searches']:>4}{r['fetches']:>4}{r['rounds']:>4}"
              f"{r['elapsed_s']:>7}{('是' if r['met'] else '否'):>6}")
    print(f"\n合计：{len(ok_rows)}/{len(rows)} 题成功，搜索 {total_searches} 次，"
          f"检索费约 {total_cost:.4f} 元，总用时 {time.perf_counter() - t_all:.1f}s")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUTPUT_DIR / f"examples_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log.write_text(json.dumps({"rows": rows, "total_searches": total_searches,
                               "total_cost_yuan": round(total_cost, 4)},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"汇总已保存：{log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
