"""Validator tests: required sections, table columns, status vocabulary, unknowns."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

from helpers import SkillTestCase, valid_minutes_text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from validate_minutes import ACTION_STATUSES, parse_minutes, validate_text  # noqa: E402


def replace_once(text: str, old: str, new: str) -> str:
    assert old in text, f"fixture no longer contains {old!r}"
    return text.replace(old, new, 1)


class ValidateMinutesTests(unittest.TestCase):
    def test_sample_minutes_is_valid(self) -> None:
        result = validate_text(valid_minutes_text())
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["ok"])
        self.assertGreaterEqual(result["stats"]["tables"], 5)
        self.assertEqual(len(result["stats"]["sections_found"]), 9)

    def test_missing_section_is_an_error(self) -> None:
        text = valid_minutes_text()
        text = re.sub(r"## 7\. Parking Lot.*?(?=## 8\.)", "", text, flags=re.S)
        result = validate_text(text)
        self.assertFalse(result["ok"])
        self.assertTrue(any("Parking Lot" in error for error in result["errors"]))

    def test_action_table_requires_all_seven_columns(self) -> None:
        text = replace_once(
            valid_minutes_text(),
            "| ID | 具体任务与预期交付结果 | 负责人 | 截止日期 | 状态 | 依赖项 / 阻塞因素 | 来源 |",
            "| ID | 具体任务与预期交付结果 | 负责人 | 截止日期 | 状态 | 依赖项 / 阻塞因素 | 备注 |",
        )
        result = validate_text(text)
        self.assertFalse(result["ok"])
        self.assertTrue(any("七列" in error for error in result["errors"]))

    def test_invalid_action_status_is_an_error(self) -> None:
        text = replace_once(valid_minutes_text(), "| 2026-10-18 | 进行中 |", "| 2026-10-18 | 办完了 |")
        result = validate_text(text)
        self.assertFalse(result["ok"])
        self.assertTrue(any("状态" in error and "非法" in error for error in result["errors"]))

    def test_blank_owner_is_an_error_but_unknown_marker_is_accepted(self) -> None:
        blank = replace_once(valid_minutes_text(), "| 王强（姓名待复核） |", "|  |")
        self.assertFalse(validate_text(blank)["ok"])

        unknown = replace_once(valid_minutes_text(), "| 王强（姓名待复核） |", "| 未说明 |")
        result = validate_text(unknown)
        self.assertTrue(result["ok"], result["errors"])

    def test_empty_action_table_is_an_error(self) -> None:
        text = valid_minutes_text()
        text = re.sub(
            r"(\| ID \| 具体任务与预期交付结果.*?\n\|[-| ]+\|\n)(?:\|.*\n)+",
            r"\1",
            text,
        )
        result = validate_text(text)
        self.assertFalse(result["ok"])
        self.assertTrue(any("没有任何数据行" in error for error in result["errors"]))

    def test_template_placeholder_is_an_error(self) -> None:
        text = valid_minutes_text() + "\n## 备注\n\n{会议标题}\n"
        result = validate_text(text)
        self.assertFalse(result["ok"])
        self.assertTrue(any("占位符" in error for error in result["errors"]))

    def test_decision_status_must_be_in_vocabulary(self) -> None:
        text = replace_once(valid_minutes_text(), "| 已确认 | 00:12:35 |", "| 已批准 | 00:12:35 |")
        result = validate_text(text)
        self.assertFalse(result["ok"])
        self.assertTrue(any("决策表" in error and "状态" in error for error in result["errors"]))

    def test_status_vocabulary_is_exact(self) -> None:
        self.assertEqual(
            ACTION_STATUSES,
            {"未开始", "进行中", "已完成", "受阻", "已取消", "未说明"},
        )

    def test_parser_keeps_subsections_inside_chapter(self) -> None:
        parsed = parse_minutes(valid_minutes_text())
        self.assertIn("agenda", parsed.sections)
        joined = "\n".join(parsed.sections["agenda"].lines)
        self.assertIn("3.1 2.0 版本范围", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
