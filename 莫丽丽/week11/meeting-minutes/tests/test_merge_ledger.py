"""Evidence-ledger merge tests: de-duplication, chronology, conflicts, IDs."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from helpers import SkillTestCase, run_script

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from merge_ledger import merge_ledgers, similarity  # noqa: E402


def segment(segment_id: str, start: str, end: str, **kwargs):
    payload = {
        "segment_id": segment_id,
        "source": "会议.m4a",
        "time_range": {"start": start, "end": end},
    }
    payload.update(kwargs)
    return payload


class MergeLedgerTests(unittest.TestCase):
    def test_duplicate_actions_are_merged_and_sources_union(self) -> None:
        merged = merge_ledgers(
            [
                segment(
                    "S1", "00:00:00", "00:30:00",
                    actions=[{
                        "action": "提交存储扩容费用估算",
                        "owner": "王强", "due": "2026-10-18", "status": "进行中",
                        "source": "00:12:00",
                    }],
                ),
                segment(
                    "S2", "00:30:00", "01:00:00",
                    actions=[{
                        "action": "提交存储扩容费用估算。",
                        "owner": "王强", "due": "2026-10-18", "status": "已完成",
                        "source": "00:42:00",
                    }],
                ),
            ]
        )
        self.assertEqual(len(merged["actions"]), 1)
        action = merged["actions"][0]
        self.assertEqual(action["id"], "A-01")
        self.assertEqual(len(action["sources"]), 2)
        self.assertEqual(action["status"], "已完成")  # later evidence wins
        self.assertTrue(any("状态按时间更新" in note for note in action["notes"]))
        self.assertEqual(merged["stats"]["duplicates_merged"], 1)

    def test_owner_and_due_conflicts_are_flagged_not_silently_chosen(self) -> None:
        merged = merge_ledgers(
            [
                segment("S1", "00:00:00", "00:30:00", actions=[{
                    "action": "输出测试排期", "owner": "赵敏", "due": "2026-10-20",
                    "status": "未开始", "source": "00:10:00",
                }]),
                segment("S2", "00:30:00", "01:00:00", actions=[{
                    "action": "输出测试排期", "owner": "王强", "due": "2026-10-25",
                    "status": "未开始", "source": "00:40:00",
                }]),
            ]
        )
        action = merged["actions"][0]
        self.assertIn("冲突", action["owner"])
        self.assertIn("冲突", action["due"])
        self.assertEqual(len(merged["conflicts"]), 2)
        fields = {conflict["field"] for conflict in merged["conflicts"]}
        self.assertEqual(fields, {"owner", "due"})
        self.assertEqual(merged["conflicts"][0]["id"], "A-01")

    def test_decisions_are_deduplicated_and_confirmed_status_kept(self) -> None:
        merged = merge_ledgers(
            [
                segment("S1", "00:00:00", "00:30:00", decisions=[{
                    "text": "2.0 首期只做离线缓存与批量导出",
                    "rationale": "资源受限", "scope": "移动端 2.0",
                    "status": "待确认", "source": "00:12:00",
                }]),
                segment("S2", "00:30:00", "01:00:00", decisions=[{
                    "text": "2.0 首期只做离线缓存与批量导出。",
                    "rationale": "资源受限", "scope": "移动端 2.0",
                    "status": "已确认", "source": "00:45:00",
                }]),
                segment("S2", "00:30:00", "01:00:00", decisions=[{
                    "text": "2.0 首期只做离线缓存与批量导出。",
                    "status": "待确认", "source": "00:50:00",
                }]),
            ]
        )
        self.assertEqual(len(merged["decisions"]), 1)
        decision = merged["decisions"][0]
        self.assertEqual(decision["status"], "已确认")
        self.assertEqual(decision["id"], "D-01")
        # A later "待确认" must not downgrade an explicit confirmation.
        self.assertFalse(any(conflict["field"] == "status" for conflict in merged["conflicts"]))

    def test_distinct_actions_get_sequential_ids_and_unknowns_preserved(self) -> None:
        merged = merge_ledgers(
            [
                segment("S1", "00:00:00", "00:30:00", actions=[
                    {"action": "整理需求清单", "owner": None, "due": None},
                    {"action": "更新发布检查表", "owner": "李雷", "due": "未说明", "status": "未开始"},
                ]),
                segment("S2", "00:30:00", "01:00:00", actions=[
                    {"action": "确认预算", "owner": "王强", "due": "2026-11-01", "status": "进行中"},
                ]),
            ]
        )
        ids = [action["id"] for action in merged["actions"]]
        self.assertEqual(ids, ["A-01", "A-02", "A-03"])
        unknown = next(action for action in merged["actions"] if action["action"] == "整理需求清单")
        self.assertEqual(unknown["owner"], "未说明")
        self.assertEqual(unknown["due"], "未说明")
        self.assertEqual(unknown["status"], "未说明")

    def test_parking_lot_owner_defaults_to_unknown(self) -> None:
        merged = merge_ledgers(
            [segment("S1", "00:00:00", "00:30:00", parking_lot=[{
                "topic": "2.1 排期", "reason": "未讨论完", "revisit": "下次会议",
            }])]
        )
        self.assertEqual(merged["parking_lot"][0]["owner"], "未说明")
        self.assertEqual(merged["parking_lot"][0]["id"], "P-01")

    def test_similarity_helper_handles_chinese_punctuation(self) -> None:
        self.assertGreaterEqual(
            similarity("提交扩容费用估算。", "提交扩容费用估算"),
            0.9,
        )
        self.assertLess(similarity("提交扩容费用估算", "准备测试环境"), 0.6)

    def test_cli_writes_outputs_and_reports_conflicts(self) -> None:
        tmp = Path(self.id().replace(".", "_") + "_tmp")
        # Use the shared temp helper instead of the current directory.
        from helpers import make_temp_dir, cleanup

        directory = make_temp_dir("ledger_cli")
        try:
            first = directory / "s1.ledger.json"
            second = directory / "s2.ledger.json"
            first.write_text(json.dumps(segment(
                "S1", "00:00:00", "00:30:00",
                actions=[{"action": "提交方案", "owner": "王强", "due": "2026-10-18", "status": "进行中"}],
            ), ensure_ascii=False), encoding="utf-8")
            second.write_text(json.dumps(segment(
                "S2", "00:30:00", "01:00:00",
                actions=[{"action": "提交方案", "owner": "李雷", "due": "2026-10-18", "status": "已完成"}],
            ), ensure_ascii=False), encoding="utf-8")
            output = directory / "merged.json"
            markdown = directory / "merged.md"
            result = run_script(
                "merge_ledger.py", str(first), str(second),
                "--output", str(output), "--markdown", str(markdown),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.exists())
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["stats"]["conflicts"], 1)
            text = markdown.read_text(encoding="utf-8")
            self.assertIn("冲突（必须人工确认）", text)
        finally:
            cleanup(directory)


if __name__ == "__main__":
    unittest.main(verbosity=2)
