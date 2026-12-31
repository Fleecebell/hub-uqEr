"""
课下作业技能 financial_claim_audit 的离线验收：不联网、不调模型。

只读导入课堂 code/ 的原版 registry / TokenCounter / tools，不改课堂文件。
为了同时验证与课堂三技能的触发边界，main() 在临时目录里拼出四技能测试包，
并把 registry 模块内存中的 SKILLS_DIR 暂时指向它；结束后还原并删临时目录。

用法（在工作区根目录）：
  python -B week11/tests/test_homework_skill.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOMEWORK = HERE.parent
WORKSPACE = HOMEWORK.parent
CODE = WORKSPACE / "code"
sys.path.insert(0, str(CODE))

import skills.registry as R  # noqa: E402
from common.paths import load_tokenizer  # noqa: E402
from harness.context import TokenCounter  # noqa: E402
from tools.registry import TOOL_IMPLS  # noqa: E402

NAME = "financial_claim_audit"

ok = 0
fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}  {detail}")


def make_bundle(destination: Path) -> Path:
    """三个只读课堂技能 + 一个课下技能，仅存在于临时目录。"""
    bundle = destination / "skills"
    shutil.copytree(CODE / "skills", bundle,
                    ignore=shutil.ignore_patterns("__pycache__", "__init__.py"))
    shutil.copytree(HOMEWORK / "skill" / NAME, bundle / NAME)
    return bundle


def run_checks() -> int:
    counter = TokenCounter(load_tokenizer())
    skill = next((s for s in R.list_skills() if s["name"] == NAME), None)
    print(f"计数口径：{'真 tokenizer' if counter.exact else '估算式'}")

    print("[1] 单一技能的三层披露")
    check("技能已注册", skill is not None)
    if not skill:
        return 1
    index = R.index_block()
    index_tokens = counter.count(index)
    body_tokens = counter.count(skill["body"])
    check("索引包含名称与何时用", NAME in index and "何时用" in index)
    check("索引远短于正文（至少 3 倍）", index_tokens * 3 < body_tokens,
          f"索引 {index_tokens} / 正文 {body_tokens}")
    print(f"      临时四技能包：索引 {index_tokens} tokens；{NAME} 正文 {body_tokens} tokens")

    entry = next((line for line in index.splitlines() if NAME in line), "")
    check("索引行只承担发现，不泄漏步骤", "拆原子说法" not in entry and "read_report_section" not in entry)

    print("[2] 触发：正例命中，边界任务不误抢")
    positives = [
        "请做财报核验：这段萤石网络 2024 年报摘要的数字和页码引用是否准确？",
        "帮我查年报出处：2024 年 OCF 54,838.82 万元那句话在第几页？",
        "帮我验算这家公司财报里的同比增长。",
        "做引用核对：年报的页码对不对？",
    ]
    for q in positives:
        got = R.match(q)
        check(f"正例 → {got}", got == [NAME], f"期望 {[NAME]}")
    negatives = [
        ("萤石网络 2024 年的营业收入是多少", []),
        ("帮我对比一下太极股份和海康威视的营收", ["company_compare"]),
        ("太极股份最近有没有什么风险", ["risk_scan"]),
        ("太极 2024 年报速览，六项指标都给我", ["annual_report_check"]),
        ("核对这张图片的尺寸", []),
        ("这段文字引用准不准", []),
    ]
    for q, expect in negatives:
        got = R.match(q)
        check(f"不误抢「{q[:16]}…」", got == expect, f"期望 {expect}，实得 {got}")

    print("[3] 正文可照做：工具名真实存在，判定三分")
    body = R.load(NAME)
    for tool in ("read_report_section", "search_report", "query_graph"):
        check(f"正文提到的 {tool} 在工具表里", tool in body and tool in TOOL_IMPLS)
    for must in ("拆原子说法", "页码取工具输出", "通过 / 不通过 / 待核实", "## 红线", "## 自检"):
        check(f"正文含「{must}」", must in body)
    check("不存在的技能返回空串", R.load("no_such_skill") == "")

    print("[4] 第三层引用文件按需存在")
    ref = Path(skill["path"]).parent / "references" / "verification_rules.md"
    text = ref.read_text(encoding="utf-8") if ref.exists() else ""
    check("细则文件存在", ref.exists())
    check("细则解释万元与元、四舍五入容差", "1 万元 = 10,000 元" in text and "半个末位" in text)
    check("细则含「不通过 / 待核实」的区分", "通过 3 / 不通过 1 / 待核实 0" in text)
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    original = R.SKILLS_DIR
    tmp = Path(tempfile.mkdtemp(prefix="week11_homework_"))
    try:
        R.SKILLS_DIR = make_bundle(tmp)
        run_checks()
    finally:
        R.SKILLS_DIR = original
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
