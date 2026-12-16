import asyncio
import io
import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

from award_agent.amounts import collect_evidence, parse_claim
from award_agent.demo import DemoClient, SCENARIOS
from award_agent.harness import run_agent
from award_agent.llm import ModelError, OpenAICompatibleClient
from award_agent.tools import DEFAULT_CORPUS, NoticeProvider, NoticeStore


class AmountTests(unittest.TestCase):
    def test_units_and_original_spans(self):
        text = "预算3亿元，中标价为人民币１，２３４．５０万元，合同另行签订。"
        evidence, = collect_evidence(text)
        self.assertEqual(evidence.amount_yuan, parse_claim("12345000元"))
        self.assertEqual(evidence.original_amount, "人民币１，２３４．５０万元")
        self.assertEqual(text[evidence.amount_start:evidence.amount_end], evidence.original_amount)
        self.assertEqual(text[evidence.start:evidence.end], evidence.excerpt)

    def test_reject_range_budget_and_rates(self):
        for text in [
            "公司已中标。项目预算5000万元。",
            "预中标5000万元，结果待确认。",
            "中标价为1万元至3万元。",
            "中标价为500元/吨。",
            "中标金额为500元港币。",
        ]:
            with self.subTest(text=text):
                self.assertEqual(collect_evidence(text), [])

    def test_approximate_amount(self):
        evidence, = collect_evidence("公司已中标，工程中标价约为6.25亿元。")
        self.assertTrue(evidence.approximate)
        self.assertEqual(evidence.amount_yuan, parse_claim("625000000元"))

    def test_invalid_claim(self):
        for amount in ["546.8", "约5亿元", "5美元", "1,20万元", "5万元至6万元"]:
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                parse_claim(amount)


class ToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = NoticeStore()
        self.provider = NoticeProvider(self.store)

    def test_all_selected_samples_have_grounded_amounts(self):
        gold_path = DEFAULT_CORPUS.with_name("gold.jsonl")
        with gold_path.open(encoding="utf-8") as file:
            gold = {row["doc_id"]: row for line in file if (row := json.loads(line))}
        self.assertEqual(len(gold), 30)
        self.assertEqual(set(gold), set(self.store.notices))
        for doc_id, row in gold.items():
            with self.subTest(doc=doc_id):
                result = self.provider.verify_award_amount(doc_id)
                self.assertEqual(result["status"], "reported_amount")
                evidence = result["evidence"]
                expected = row["expected_amount"]
                # The source annotation may include an approximation marker.
                for marker in ("约为", "约"):
                    if expected.startswith(marker):
                        expected = expected.removeprefix(marker).strip()
                        break
                self.assertEqual(parse_claim(expected), parse_claim(evidence["original_amount"]))
                source_start = self.store.notices[doc_id].source_start
                a, b = evidence["amount_span"]
                expected_start, expected_end = row["amount_source_span"]
                self.assertGreaterEqual(source_start + a, expected_start)
                self.assertEqual(source_start + b, expected_end)

    def test_search_respects_company_and_top_k(self):
        hits = self.provider.search_notices("中国中铁", "重大工程", 1)["hits"]
        self.assertEqual([hit["doc_id"] for hit in hits], ["notice-01"])
        self.assertEqual(self.provider.search_notices("火星咖啡馆")["status"], "no_results")
        self.assertEqual(len(self.provider.search_notices(keyword="中标", top_k=2)["hits"]), 2)

    def test_direct_verification_statuses(self):
        examples = {
            "546.8亿元": "match",
            "5468000万元": "match",
            "548.6亿元": "conflict",
        }
        for value, status in examples.items():
            with self.subTest(value=value):
                self.assertEqual(self.provider.verify_award_amount("notice-01", value)["status"], status)
        self.assertEqual(self.provider.verify_award_amount("notice-99")["status"], "notice_not_found")

    def test_distinguish_empty_and_ambiguous_evidence(self):
        demo = self.store.notices["notice-01"]
        for text, status in [
            ("中标价100万元。另一个项目中标200万元。", "ambiguous"),
            ("预算100万元。", "insufficient_evidence"),
        ]:
            with self.subTest(status=status):
                self.store.notices[demo.doc_id] = replace(demo, text=text, source_start=0)
                self.assertEqual(self.provider.verify_award_amount(demo.doc_id)["status"], status)

    async def test_bad_params_return_tool_result(self):
        result = await self.provider.call("verify_award_amount", {"doc_id": "notice-01", "claimed_amount": 7})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_type"], "exec_error")
        self.assertEqual(json.loads(result["content"])["status"], "invalid_arguments")
        result = await self.provider.call("search_notices", {"company": "中国中铁", "top_k": True})
        self.assertFalse(result["ok"])


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = NoticeProvider(NoticeStore())

    async def test_seven_offline_routes(self):
        expected = {
            "conflict": ["found", "conflict"], "match": ["match"],
            "conversion": ["found", "match"], "source": ["reported_amount"],
            "missing": ["no_results"], "bad_id": ["notice_not_found"], "clarify": ["found"],
        }
        for name, statuses in expected.items():
            with self.subTest(name=name):
                case = SCENARIOS[name]
                trace = await run_agent(case.question, self.provider, DemoClient(case))
                self.assertEqual([s["observation"]["status"] for s in trace.steps], statuses)
                self.assertTrue(trace.final_answer)
                if len(trace.steps) == 2:
                    first, second = trace.steps
                    self.assertEqual(first["observation"]["hits"][0]["doc_id"], second["args"]["doc_id"])

    async def test_parallel_calls_return_one_result_per_id_at_budget_limit(self):
        class BatchClient:
            def chat(self, messages, tools):
                if tools is not None:
                    return {
                        "tool_calls": [
                            {"id": call_id, "type": "function",
                             "function": {"name": "verify_award_amount", "arguments": "{}invalid"}}
                            for call_id in ("a", "b")
                        ],
                    }
                tool_messages = [m for m in messages if m["role"] == "tool"]
                assert [m["tool_call_id"] for m in tool_messages] == ["a", "b"]
                return {"content": "收尾"}

        trace = await run_agent("测试", self.provider, BatchClient(), max_steps=1)
        self.assertEqual(
            [s["observation"]["status"] for s in trace.steps],
            ["invalid_arguments", "step_limit"],
        )
        self.assertEqual(trace.final_answer, "收尾")


class TransportTests(unittest.TestCase):
    def test_live_path_sends_and_receives_two_tool_calls(self):
        requests = []
        seen_ids = []

        def tool_reply(call_id, name, args):
            return {
                "content": None,
                "tool_calls": [{
                    "id": call_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }],
            }

        def simulated_http(request, timeout):
            payload = json.loads(request.data)
            requests.append(payload)
            self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer test-only")
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            self.assertEqual(payload["tool_choice"], "auto")
            self.assertIn("verify_award_amount", [t["function"]["name"] for t in payload["tools"]])
            if len(requests) == 1:
                message = tool_reply("search-id", "search_notices", {"company": "中国中铁"})
            else:
                assistant, tool = payload["messages"][-2:]
                self.assertEqual(assistant["role"], "assistant")
                self.assertEqual(assistant["tool_calls"][0]["id"], tool["tool_call_id"])
                self.assertEqual(tool["role"], "tool")
                seen_ids.append(tool["tool_call_id"])
                result = json.loads(tool["content"])
                if len(requests) == 2:
                    doc = result["hits"][0]["doc_id"]
                    message = tool_reply(
                        "verify-id", "verify_award_amount", {"doc_id": doc, "claimed_amount": "548.6亿元"},
                    )
                else:
                    self.assertEqual(result["status"], "conflict")
                    self.assertEqual(result["evidence"]["original_amount"], "546.8亿元")
                    message = {"content": "模拟 API：金额有出入。"}
            return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

        with patch.dict(os.environ, {"LLM_API_KEY": "test-only"}, clear=True):
            with patch("award_agent.llm.urlopen", side_effect=simulated_http):
                provider = NoticeProvider(NoticeStore())
                trace = asyncio.run(run_agent("帮我核对中国中铁中标金额", provider, OpenAICompatibleClient()))
        self.assertEqual(seen_ids, ["search-id", "verify-id"])
        self.assertEqual(trace.final_answer, "模拟 API：金额有出入。")

    def test_missing_model_credentials(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ModelError):
            OpenAICompatibleClient()
