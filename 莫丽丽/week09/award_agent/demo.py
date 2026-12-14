"""用预设模型回包离线演示两个真实 Python 工具。"""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    question: str
    claim: str | None = None
    company: str = ""
    keyword: str = ""
    doc_id: str = ""


SCENARIOS = {
    "conflict": Scenario(
        "中国中铁那条重大工程消息，合计中标 548.6 亿元，对吗？",
        "548.6亿元", "中国中铁", "重大工程",
    ),
    "match": Scenario("核对资料 notice-01 的中标金额是不是 546.8 亿元？", "546.8亿元", doc_id="notice-01"),
    "conversion": Scenario(
        "中国中铁那条重大工程中标消息写的是 5468000 万元吗？",
        "5468000万元", "中国中铁", "重大工程",
    ),
    "source": Scenario("资料 notice-09 的原文中标价是多少？", doc_id="notice-09"),
    "missing": Scenario("能核对火星咖啡馆天文台工程中标 5 万元吗？", "5万元", "火星咖啡馆", "天文台"),
    "bad_id": Scenario("核对资料 notice-99 的中标金额 5000 元。", "5000元", doc_id="notice-99"),
    "clarify": Scenario("核对中国铁建中标 49.67 亿元。", "49.67亿元", "中国铁建"),
}


def _call(name: str, args: dict) -> dict:
    return {
        "content": None,
        "tool_calls": [{
            "id": f"demo_{name}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }],
    }


def _answer(result: dict) -> str:
    status = result["status"]
    if status not in {"match", "conflict", "reported_amount"}:
        return result["message"]
    source = result["source"]
    evidence = result["evidence"]
    amount = evidence["original_amount"]
    if evidence["approximate"]:
        amount = f"约 {amount}"
    if status == "match":
        decision = f"数值一致。按原文所报金额为 {amount}。"
    elif status == "conflict":
        decision = f"数值有出入。你给出的是 {result['claimed_amount']}，原文所报为 {amount}。"
    else:
        decision = f"原文所报中标金额为 {amount}。"
    return (
        f"{decision}\n资料 [{source['doc_id']}]《{source['title']}》\n"
        f"证据「{evidence['excerpt']}」"
    )


class DemoClient:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario

    def chat(self, messages: list[dict], tools: list[dict] | None) -> dict:
        replies = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        args = {}
        if self.scenario.claim is not None:
            args["claimed_amount"] = self.scenario.claim
        if not replies:
            if self.scenario.doc_id:
                return _call("verify_award_amount", {**args, "doc_id": self.scenario.doc_id})
            return _call(
                "search_notices",
                {"company": self.scenario.company, "keyword": self.scenario.keyword},
            )
        result = replies[-1]
        if result["status"] == "found":
            hits = result["hits"]
            if len(hits) > 1:
                options = "\n".join(f"[{item['doc_id']}] {item['title']}" for item in hits)
                return {"content": f"有多条候选资料，请指定其中一条。\n{options}"}
            if tools:
                return _call("verify_award_amount", {**args, "doc_id": hits[0]["doc_id"]})
            return {"content": "已找到候选资料，本轮没有剩余工具调用次数来核对金额。"}
        return {"content": _answer(result)}
