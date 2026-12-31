"""
不写课堂目录地量技能 token：只读导入原版 registry，用内存中的 SKILLS_DIR 切换目录。
生成 evidence/skill_metrics.json。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
CODE = WORKSPACE / "code"
sys.path.insert(0, str(CODE))

os.environ.setdefault(
    "TOKENIZER_PATH",
    str(WORKSPACE.parent.parent / "第七周 抽取任务" / "week07" / "pretrain_models" / "Qwen3-0.6B"),
)

from common.paths import load_tokenizer  # noqa: E402
from harness.context import TokenCounter  # noqa: E402
from skills import registry as R  # noqa: E402

NAME = "financial_claim_audit"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    counter = TokenCounter(load_tokenizer())
    original_dir = R.SKILLS_DIR
    tmp = Path(tempfile.mkdtemp(prefix="week11_metrics_"))
    try:
        # 课堂原版三技能：只读引用原目录
        R.SKILLS_DIR = original_dir
        course_items = R.list_skills()
        course_index = R.index_block()
        course_bodies = {s["name"]: counter.count(s["body"]) for s in course_items}

        # 课下技能单独一份
        R.SKILLS_DIR = HERE / "skill"
        solo_items = R.list_skills()
        solo_index = R.index_block()
        solo_skill = next(s for s in solo_items if s["name"] == NAME)
        solo_body = counter.count(solo_skill["body"])
        ref = Path(solo_skill["path"]).parent / "references" / "verification_rules.md"

        # 临时拼四技能包：三课堂技能副本 + 课下技能
        bundle = tmp / "skills"
        shutil.copytree(original_dir, bundle,
                        ignore=shutil.ignore_patterns("__pycache__", "__init__.py"))
        shutil.copytree(HERE / "skill" / NAME, bundle / NAME)
        R.SKILLS_DIR = bundle
        combined_items = R.list_skills()
        combined_index = R.index_block()
        bodies = {s["name"]: counter.count(s["body"]) for s in combined_items}

        positives = [
            "请做财报核验：这段萤石网络 2024 年报摘要的数字和页码引用是否准确？",
            "帮我查年报出处：2024 年 OCF 54,838.82 万元那句话在第几页？",
            "帮我验算这家公司财报里的同比增长。",
            "做引用核对：年报的页码对不对？",
        ]
        negatives = {
            "萤石网络 2024 年的营业收入是多少": [],
            "帮我对比一下太极股份和海康威视的营收": ["company_compare"],
            "太极股份最近有什么风险": ["risk_scan"],
            "太极 2024 年报速览，六项指标都给我": ["annual_report_check"],
            "核对这张图片的尺寸": [],
            "这段文字引用准不准": [],
        }
        data = {
            "measured_at": datetime.now().isoformat(timespec="seconds"),
            "token_counter": "Qwen3-0.6B tokenizer" if counter.exact else "estimate",
            "course_original": {
                "skills": [s["name"] for s in course_items],
                "index_tokens": counter.count(course_index),
                "all_bodies_tokens": sum(course_bodies.values()),
            },
            "homework_skill_alone": {
                "skill": NAME,
                "index_tokens": counter.count(solo_index),
                "body_tokens": solo_body,
                "reference_tokens": counter.count(ref.read_text(encoding="utf-8")),
            },
            "combined_four_skill_bundle": {
                "skills": [s["name"] for s in combined_items],
                "index_tokens": counter.count(combined_index),
                "all_bodies_tokens": sum(bodies.values()),
                "body_tokens_by_skill": bodies,
            },
            "marginal_index_tokens_when_added_to_course": (
                counter.count(combined_index) - counter.count(course_index)
            ),
            "trigger_cases": [
                {"question": q, "expected": [NAME], "got": R.match(q)} for q in positives
            ] + [
                {"question": q, "expected": expected, "got": R.match(q)}
                for q, expected in negatives.items()
            ],
        }
        out = HERE / "evidence" / "skill_metrics.json"
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    finally:
        R.SKILLS_DIR = original_dir
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
