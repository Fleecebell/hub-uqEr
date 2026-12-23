import unittest
from unittest.mock import Mock
from agent import ask, render, search

DOC = dict(title="Example", text="Recorded in 2020.", url="https://example.org/")
PLAN = dict(tool="wiki_en", query="example")


class AgentTests(unittest.TestCase):
    def test_success(self):
        model = Mock(side_effect=[PLAN, dict(id=1, answer="2020")])
        trace = ask("When?", model, lambda *_: [DOC])
        self.assertIn("2020 [1]", render(trace))
        self.assertIn(DOC["url"], render(trace))
        self.assertEqual(model.call_args.args[1]["documents"][0]["text"], DOC["text"])

    def test_reject_invalid_citation_or_number(self):
        for output in [dict(id=9, answer="2020"), dict(id=1, answer="2030"),
                       dict(id=1, answer="https://bad.example")]:
            trace = ask("When?", Mock(side_effect=[PLAN, output]), lambda *_: [DOC])
            self.assertIn("首条搜索摘录", trace["answer"])

    def test_failed_tool_recovery(self):
        lookup = Mock(side_effect=[TimeoutError(), [DOC]])
        trace = ask("When?", Mock(side_effect=[PLAN, dict(id=1, answer="2020")]), lookup)
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(trace["answer"], "2020 [1]")

    def test_no_evidence(self):
        lookup = Mock(return_value=[])
        trace = ask("When?", lambda *_: PLAN, lookup)
        self.assertLessEqual(lookup.call_count, 3)
        self.assertIn("未取得", trace["answer"])

    def test_local_model_down(self):
        trace = ask("When?", Mock(side_effect=OSError()), lambda *_: [DOC])
        self.assertIn(DOC["text"], trace["answer"])

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            search("unknown", "test")
        with self.assertRaises(ValueError):
            ask("   ")


if __name__ == "__main__":
    unittest.main()
