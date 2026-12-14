"""
跑一遍自测题：逐题跑 Agent、规则判分、出报告。

用法（在 code/ 目录下执行）：
  python week09/eval.py                     # 全量 13 条
  python week09/eval.py --only H3-01,H3-03  # 只跑指定的题
  python week09/eval.py --limit 3           # 只跑前 3 条（调脚本用）

产物：week09/outputs/week09_<时间戳>.json（逐题明细）与同名 .md（给人看的报告）。
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from week09 import agent, console, judge  # noqa: E402
from week09.runner import load_dotenv  # noqa: E402

LEVEL_NAME = {
    "L1": "L1 单工具·参数正确",
    "L2": "L2 多步·编排",
    "L3": "L3 失败·恢复",
    "L4": "L4 边界·拒答",
}


def load_cases() -> list[dict]:
    payload = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    return payload["cases"]


def aggregate(results: list[dict]) -> dict:
    def rate(rows, key):
        return round(sum(1 for r in rows if r.get(key)) / len(rows), 4) if rows else 0.0

    by_level = {}
    for level in ("L1", "L2", "L3", "L4"):
        rows = [r for r in results if r["level"] == level]
        if rows:
            by_level[level] = {
                "name": LEVEL_NAME[level],
                "n": len(rows),
                "passed": sum(1 for r in rows if r["passed"]),
                "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
            }

    base = [by_level[lv]["pass_rate"] for lv in ("L1", "L2") if lv in by_level]
    reliable = [by_level[lv]["pass_rate"] for lv in ("L3", "L4") if lv in by_level]
    # 溯源率只统计「真正判了溯源」的题；拒答题的数字多是举例，算进去会把指标拉偏
    scored = [r for r in results if r.get("grounded_scored", True)]
    fabricated = [r for r in scored if r["fabricated"]]

    return {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "by_level": by_level,
        "base_score": round(sum(base) / len(base), 4) if base else None,
        "reliability_score": round(sum(reliable) / len(reliable), 4) if reliable else None,
        "tool_selection_rate": rate(results, "tool_ok"),
        "args_exact_rate": rate(results, "args_ok"),
        "avg_steps": round(sum(r["steps"] for r in results) / len(results), 2),
        "avg_groundedness": round(sum(r["groundedness"] for r in scored) / len(scored), 3) if scored else 1.0,
        "grounded_cases": len(scored),
        "cases_with_fabrication": len(fabricated),
    }


def _problems(result: dict) -> list[str]:
    """把一条失败结果翻译成几个能看懂的原因。"""
    problems = []
    if not result["tool_ok"]:
        problems.append("工具不对")
    if not result["args_ok"]:
        problems.append("参数不对")
    if not result["steps_ok"]:
        problems.append(f"步数{result['steps']}")
    if not result["contains_ok"]:
        problems.append("缺要点")
    if result["violations"]:
        problems.append("违规:" + "/".join(result["violations"]))
    if not result["refuse_ok"]:
        problems.append("拒答行为不对")
    if result["groundedness"] < 0.8:
        problems.append(f"溯源率{result['groundedness']:.2f}")
    return problems


def render_console(summary: dict, results: list[dict]) -> str:
    """终端里只打一张紧凑的成绩单；完整报告在 .md 里。"""
    base = "—" if summary["base_score"] is None else f"{summary['base_score'] * 100:.0f}%"
    reliable = "—" if summary["reliability_score"] is None else f"{summary['reliability_score'] * 100:.0f}%"

    levels = "   ".join(
        f"{lv} {v['passed']}/{v['n']}" for lv, v in summary["by_level"].items()
    )
    lines = [
        "",
        "=" * 68,
        f"通过 {summary['passed']}/{summary['total']}      基础分 {base}      可靠分 {reliable}",
        f"{levels}",
        f"工具选择 {summary['tool_selection_rate'] * 100:.0f}%   "
        f"参数 {summary['args_exact_rate'] * 100:.0f}%   "
        f"平均步数 {summary['avg_steps']}   "
        f"溯源率 {summary['avg_groundedness'] * 100:.1f}%",
    ]
    failed = [r for r in results if not r["passed"]]
    if failed:
        detail = "；".join(f"{r['id']}（{'、'.join(_problems(r))}）" for r in failed)
        lines.append(f"未通过：{detail}")
    lines.append("=" * 68)
    return "\n".join(lines)


def render_markdown(summary: dict, results: list[dict], meta: dict) -> str:
    # 只跑部分题（--only / --limit）时，可能一级都没有，两个总分就是 None
    base = "—" if summary["base_score"] is None else f"{summary['base_score'] * 100:.0f}%"
    reliable = "—" if summary["reliability_score"] is None else f"{summary['reliability_score'] * 100:.0f}%"

    lines = [
        "# 第 9 周作业 · 工具调用自测报告",
        "",
        f"- 时间：{meta['time']}",
        f"- 题数：{summary['total']} 条",
        f"- 通过：**{summary['passed']} / {summary['total']}**",
        "",
        "## 两个总分（刻意不合并）",
        "",
        "| 维度 | 分数 | 含义 |",
        "|---|---|---|",
        f"| 基础分（L1+L2） | **{base}** | 会不会用：选工具、传参数、编排 |",
        f"| 可靠分（L3+L4） | **{reliable}** | 能不能信：坏了会救、该拒就拒 |",
        "",
        "## 逐级通过率",
        "",
        "| 级别 | 通过 / 总数 |",
        "|---|---|",
    ]
    for value in summary["by_level"].values():
        lines.append(f"| {value['name']} | {value['passed']} / {value['n']} |")

    lines += [
        "",
        "## 过程与结果指标",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 工具选择准确率 | {summary['tool_selection_rate'] * 100:.0f}% |",
        f"| 参数精确率 | {summary['args_exact_rate'] * 100:.0f}% |",
        f"| 平均步数 | {summary['avg_steps']} |",
        f"| 平均溯源率（{summary['grounded_cases']} 条数据题） | {summary['avg_groundedness'] * 100:.1f}% |",
        f"| 出现编造数字的题 | {summary['cases_with_fabrication']} 条 |",
    ]

    failed = [r for r in results if not r["passed"]]
    if failed:
        lines += ["", "## 未通过的题", "", "| 题号 | 级别 | 问题 | 答案摘要 |", "|---|---|---|---|"]
        for r in failed:
            problems = _problems(r)
            excerpt = (r["answer_excerpt"] or "").replace("\n", " ")[:60]
            lines.append(f"| {r['id']} | {r['level']} | {'、'.join(problems)} | {excerpt} |")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    console.ensure_utf8()
    parser = argparse.ArgumentParser(description="第 9 周作业 · 自测跑分")
    parser.add_argument("--only", default="", help="只跑指定题号，逗号分隔")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条")
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args(argv)

    load_dotenv(HERE / ".env")
    try:
        agent.install_prompt()
    except RuntimeError as e:
        print(f"[环境错误] {e}")
        return 4
    if not (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")):
        print("[配置错误] 没有找到 LLM_API_KEY，请先配 week09/.env（见 .env.example）。")
        return 2

    cases = load_cases()
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]
        if not cases:
            print(f"没有匹配的题号：{args.only}")
            return 1
    if args.limit:
        cases = cases[: args.limit]

    print(f"跑 {len(cases)} 条 · 规则判分 · 温度 0\n")
    results = []
    for i, case in enumerate(cases, 1):
        traj = asyncio.run(agent.run(case["question"], max_steps=args.max_steps)).to_dict()
        result = judge.judge_case(case, traj)
        result["trajectory"] = traj          # 存证：工具名、参数、观察、耗时都在里面
        results.append(result)
        flag = "PASS" if result["passed"] else "FAIL"
        print(f"[{i:02d}/{len(cases)}] {flag} {result['id']:<7} {result['level']}  "
              f"steps={result['steps']} tools={','.join(result['actual_tools']) or '-'}")

    summary = aggregate(results)
    meta = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "n": len(cases)}
    markdown = render_markdown(summary, results, meta)

    out_dir = HERE / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {"meta": meta, "summary": summary, "results": results}
    (out_dir / f"week09_{stamp}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"week09_{stamp}.md").write_text(markdown, encoding="utf-8")

    print("\n" + render_console(summary, results))
    print(f"\n完整报告已保存：week09/outputs/week09_{stamp}.md / .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
