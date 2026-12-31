#!/usr/bin/env python3
"""
run_homework_demo.py — Week 11 作业端到端自测与演示脚本（不联网、零第三方依赖）

演示并验证 4 件事：
1. 三层渐进式披露的真实 Token 账本（借助 Week 11 的 TokenCounter）：
   第 1 层常驻索引 vs 第 2 层 SKILL.md 正文 vs 第 3 层 references 模板。
2. Week 11 技能注册表（skills.registry.match）的规则触发精准率（正例命中 + 负例零误触）。
3. 正文按需加载（skills.registry.load）与不存在技能的安全兜底（返回空串不抛异常）。
4. 调用新 Skill 内置扫描与生成脚本，自动输出：
   - sample_outputs/WEEK11_CODE_ROADMAP.md（Week 11 代码学习路径）
   - sample_outputs/COURSE_STUDY_PLAN.md（全课程学习计划）

用法（在当前作业目录下运行）：
  python run_homework_demo.py
  python run_homework_demo.py --project-root "<你的课程项目根目录>"
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import skills.registry as R
from harness.context import TokenCounter

ok = 0
fail = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  [PASS] {label}")
    else:
        fail += 1
        print(f"  [FAIL] {label}  {detail}")


def infer_course_root() -> Path | None:
    """如果作业包位于 <PROJECT_ROOT>/homework/<dir>/ 下，跳过 homework 目录自动找到 <PROJECT_ROOT>。"""
    for parent in HERE.parents:
        if parent.name.lower() == "homework":
            continue
        for child in parent.iterdir():
            if child == HERE or not child.is_dir():
                continue
            if child.name.lower().startswith("week11"):
                return parent
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Week 11 homework verification & demo.")
    ap.add_argument(
        "--project-root", default="",
        help="Optional path to the course root containing week11*; auto-detected if placed under homework/.",
    )
    ap.add_argument("--skip-generate", action="store_true", help="Only test skill registry without scanning course dir.")
    args = ap.parse_args()

    counter = TokenCounter(None)
    skill_dir = HERE / "skills" / "week11_study_planner"
    refs_dir = skill_dir / "references"

    print("=== [1] 三层渐进式披露：Token 开销对比 ===")
    items = R.list_skills()
    names = [s["name"] for s in items]
    check("注册表发现 week11_study_planner", "week11_study_planner" in names, str(names))

    idx_text = R.index_block()
    body_text = R.load("week11_study_planner")
    refs_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(refs_dir.glob("*.md"))
    )

    t_idx = counter.count(idx_text)
    t_body = counter.count(body_text)
    t_refs = counter.count(refs_text)
    t_all = t_idx + t_body + t_refs
    saved_pct = (1.0 - t_idx / max(t_all, 1)) * 100.0

    print(f"      第 1 层常驻索引 : {t_idx} tokens")
    print(f"      第 2 层 SKILL 正文: {t_body} tokens")
    print(f"      第 3 层 references: {t_refs} tokens")
    print(f"      未命中时节省比例 : {saved_pct:.1f}% (仅付 {t_idx} / {t_all} tokens)")
    check("索引层显著小于正文+参考总量", t_idx * 5 < t_all, f"{t_idx} vs {t_all}")

    print("\n=== [2] 规则触发精准率测试 (skills.registry.match) ===")
    cases = [
        ("帮我总结 week11 的代码学习路径", ["week11_study_planner"]),
        ("给我制定整个课程的学习计划和复习计划", ["week11_study_planner"]),
        ("记忆与技能这一周的代码应该怎么看代码", ["week11_study_planner"]),
        ("贵州茅台 2024 年营业收入是多少", []),
        ("把这段英文翻译成中文", []),
    ]
    for query, expected in cases:
        got = R.match(query)
        check(f"「{query}」 -> {got or '不触发'}", got == expected, f"期望 {expected}")

    print("\n=== [3] 正文按需加载与兜底测试 (skills.registry.load) ===")
    check("按名加载返回完整步骤与自检", "步骤" in body_text and "自检" in body_text)
    check("不存在的技能返回空串不抛异常", R.load("non_existent_skill") == "")

    if not args.skip_generate:
        print("\n=== [4] 端到端执行 Skill 脚本生成两份 Markdown ===")
        course_root = Path(args.project_root).resolve() if args.project_root else infer_course_root()
        if not course_root or not course_root.exists():
            print("  [SKIP] 未检测到包含 week11* 的课程根目录；可通过 --project-root 指定目录运行生成演示。")
        else:
            out_dir = HERE / "sample_outputs"
            out_dir.mkdir(parents=True, exist_ok=True)
            script = skill_dir / "scripts" / "scan_week11_and_course.py"
            cmd = [
                sys.executable, str(script),
                "--root", str(course_root),
                "--generate",
                "--out-dir", str(out_dir),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if res.stdout:
                for line in res.stdout.strip().splitlines():
                    print(f"      {line}")
            if res.returncode != 0 and res.stderr:
                print(f"      STDERR: {res.stderr.strip()}")
            check("扫描与生成脚本退出码为 0", res.returncode == 0, f"rc={res.returncode}")
            p_road = out_dir / "WEEK11_CODE_ROADMAP.md"
            p_plan = out_dir / "COURSE_STUDY_PLAN.md"
            check("产出 WEEK11_CODE_ROADMAP.md 非空", p_road.exists() and p_road.stat().st_size > 500)
            check("产出 COURSE_STUDY_PLAN.md 非空", p_plan.exists() and p_plan.stat().st_size > 500)

    print(f"\n最终自测结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
