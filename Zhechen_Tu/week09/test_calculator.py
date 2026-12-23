import json
import unittest
from unittest.mock import Mock
from calculator import execute, run


def call(op, a, b):
    return {"function": {"name": "calculate", "arguments": {"operation": op, "a": a, "b": b}}}


class CalculatorTests(unittest.TestCase):
    def test_decimal(self):
        self.assertEqual(execute(call("add", 0.1, 0.2))["result"], "0.3")
        self.assertEqual(execute(call("divide", -1, 8))["result"], "-0.125")

    def test_invalid(self):
        for item in [call("divide", 1, 0), call("add", True, 3), call("sum", 1, 2),
                     call("add", "2+2", 1), call("add", float("inf"), 3),
                     {"function": {"name": "other"}}, call("add", 10**12, 1)]:
            self.assertFalse(execute(item)["ok"])

    def test_wrong_reply(self):
        fake = Mock(side_effect=[{"tool_calls": [call("multiply", 7, 9)]}, {"content": "62"}])
        trace = run("7 * 9", fake)
        self.assertEqual(trace["status"], "fallback")
        self.assertIn("63", trace["answer"])
        self.assertEqual(json.loads(trace["messages"][-2]["content"])["result"], "63")

    def test_no_call(self):
        fake = Mock(return_value={"content": "wrong"})
        trace = run("7 * 9", fake)
        self.assertEqual(fake.call_count, 2)
        self.assertEqual(trace["status"], "no_single_call")

    def test_multiple_calls(self):
        fake = Mock(return_value={"tool_calls": [call("add", 1, 2)] * 2})
        self.assertEqual(run("1 + 2", fake)["status"], "no_single_call")
        self.assertEqual(fake.call_count, 1)


if __name__ == "__main__":
    unittest.main()
