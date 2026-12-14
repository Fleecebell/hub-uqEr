import asyncio
import importlib.util
import json
import os
import unittest
from unittest.mock import patch

import app
from award_agent.chat import answer, audit_amounts
from award_agent.library import Library
from award_agent.providers import connect
from evaluate import CASES, evaluate_articles, judge


class FullLibraryTests(unittest.TestCase):
    def setUp(self):
        self.library = Library()

    def test_full_articles_and_positions(self):
        self.assertEqual(len(self.library.store.notices), 120)
        for key in ["notice-09", "notice-26", "notice-27", "doc-458877f0", "doc-24e88d5d"]:
            evidence = self.library.verify_award_amount(key)["evidence"]
            text = self.library.store.notices[key].text
            a, b = evidence["amount_span"]
            self.assertEqual(text[a:b], evidence["original_amount"])
        self.assertEqual(self.library.verify_award_amount("notice-27")["evidence"]["amount_yuan"], "6247870000")

    def test_pages_and_counts(self):
        first = self.library.search_notices("中国铁建", top_k=1)
        second = self.library.search_notices("中国铁建", top_k=1, offset=1)
        self.assertTrue(first["has_more"])
        self.assertNotEqual(first["hits"], second["hits"])
        key = max(self.library.store.notices, key=lambda k: len(self.library.store.notices[k].text))
        first = self.library.read_notice(key)
        second = self.library.read_notice(key, first["next_start"])
        self.assertEqual(first["text"] + second["text"], self.library.store.notices[key].text[:1600])

    def test_comparison_boundaries(self):
        good = self.library.compare_awards("notice-01", "notice-02")
        self.assertEqual(good["difference_yuan"], "53886000000")
        self.assertEqual(good["larger"], "notice-01")
        bad = self.library.compare_awards("notice-01", "doc-5259811f")
        self.assertEqual(bad["status"], "cannot_compare")

    def test_follow_up(self):
        q = "列出中国铁建的资料"
        first = app.chat({"question": q})
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": first["final_answer"]}]
        second = app.chat({"question": "第一条", "history": history})
        self.assertEqual(second["steps"][0]["args"]["doc_id"], "notice-06")
        with self.assertRaises(ValueError):
            app.chat({"question": "继续", "history": [{"role": "system", "content": "x"}] * 2})

    def test_judge_rejects_wrong_link_and_amount(self):
        case = CASES[5]
        trace = app.chat({"question": case["question"]})
        self.assertTrue(judge(case, trace)["passed"])
        trace["steps"][1]["args"]["doc_id"] = "notice-02"
        self.assertFalse(judge(case, trace)["route"])
        trace["final_answer"] = "notice-01 金额有出入，原文为 123 元"
        self.assertFalse(judge(case, trace)["answer_hit"])

    def test_audit_separates_claim_and_evidence(self):
        trace = app.chat({"question": "中国中铁重大工程是548.6亿元吗？"})
        trace["final_answer"] = "用户写548.6亿元，正文5468000万元，另有999元。"
        audit = audit_amounts(trace)
        self.assertEqual(audit["question_only"], ["548.6亿元"])
        self.assertEqual(audit["from_tool"], ["5468000万元"])
        self.assertEqual(audit["unsupported"], ["999元"])

    def test_full_evaluation_population(self):
        rows = evaluate_articles()
        self.assertEqual(len(rows), 120)
        self.assertEqual(sum(bool(r["labels"]) for r in rows), 87)

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "需要 MCP SDK")
    def test_real_stdio_with_simulated_model(self):
        def scripted(client, messages, tools):
            self.assertEqual(len(tools), 4)
            if messages[-1]["role"] == "tool":
                self.assertEqual(messages[-1]["tool_call_id"], "check")
                self.assertEqual(json.loads(messages[-1]["content"])["status"], "match")
                return {"content": "资料 notice-01 的 546.8亿元与原文一致。"}
            return {"tool_calls": [{"id": "check", "type": "function", "function": {
                "name": "verify_award_amount",
                "arguments": json.dumps({"doc_id": "notice-01", "claimed_amount": "546.8亿元"}),
            }}]}

        async def run():
            async with connect("mcp") as provider:
                self.assertEqual(provider.info["transport"], "stdio")
                self.assertEqual(len(provider.openai_tools()), 4)
                invalid = await provider.call("verify_award_amount", {"doc_id": "notice-01", "claimed_amount": "5"})
                self.assertEqual(invalid["error_type"], "exec_error")
                return await answer("核对 notice-01", "model", "mcp", provider=provider)

        with patch.dict(os.environ, {"LLM_API_KEY": "local-test", "LLM_MODEL": "test"}):
            with patch("award_agent.llm.OpenAICompatibleClient.chat", scripted):
                trace = asyncio.run(run())
        self.assertEqual(trace["steps"][0]["observation"]["status"], "match")
