"""Shared web and evaluation entry point."""
import json
import re
import time
from dataclasses import asdict

from .amounts import parse_claim
from .demo import _answer
from .harness import run_agent, SYSTEM_PROMPT
from .llm import OpenAICompatibleClient
from .providers import connect

DOC = re.compile(r"(?:notice-\d+|doc-[0-9a-f]{8})", re.I)
AMOUNT = re.compile(r"[\d,，]+(?:\.\d+)?\s*(?:亿元|万元|元)")
NO_TOOLS_PROMPT = "你是历史中标消息核对助手。本轮没有资料库。请直接回答，说明证据和不确定性，无法核实时请如实说明。"


def amounts_in(text):
    amounts = {}
    for raw in AMOUNT.findall(text):
        raw = raw.strip(",，")
        try:
            amounts[parse_claim(raw)] = raw
        except ValueError:
            continue
    return amounts


def audit_amounts(trace):
    """Check numeric provenance separately from the meaning of each assertion."""
    question = amounts_in(trace["question"])
    observed = {}
    for step in trace["steps"]:
        data = step["observation"]
        # A user claim echoed by the tool is not independent evidence.
        payload = {key: value for key, value in data.items() if key not in {"claimed_amount", "claimed_yuan"}}
        observed.update(amounts_in(json.dumps(payload, ensure_ascii=False)))
        if data.get("difference_yuan"):
            observed.update(amounts_in(data["difference_yuan"] + "元"))
    audit = {"from_tool": [], "question_only": [], "unsupported": []}
    for value, raw in amounts_in(trace["final_answer"]).items():
        if value in observed:
            audit["from_tool"].append(raw)
        elif value in question:
            audit["question_only"].append(raw)
        else:
            audit["unsupported"].append(raw)
    return audit


def request(name, args, index):
    return {"content": None, "tool_calls": [{
        "id": f"rule_{index}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }]}


def describe(data):
    status = data["status"]
    if status == "page":
        return f"[{data['source']['doc_id']}] {data['source']['title']}\n{data['text']}"
    if status == "compared":
        label = "约" if data["approximate"] else ""
        larger = f"{data['larger']} 金额较高" if data["larger"] else "两笔金额相同"
        return f"{larger}，差额{label}{data['difference_yuan']}元。\n\n" + "\n\n".join(
            _answer(item) for item in data["items"])
    if status == "ambiguous":
        return data["message"] + "\n" + "\n".join(x["excerpt"] for x in data["candidates"])
    return _answer(data)


class RuleClient:
    """Offline demonstration only. Its actions use the same tool protocol as the model."""

    def chat(self, messages, tools):
        user_index = max(i for i, m in enumerate(messages) if m["role"] == "user")
        question = messages[user_index]["content"]
        previous = messages[user_index - 1]["content"] if user_index > 1 else ""
        earlier_question = messages[user_index - 2]["content"] if user_index > 2 else ""
        observations = [json.loads(m["content"]) for m in messages[user_index + 1:] if m["role"] == "tool"]
        docs = list(dict.fromkeys(DOC.findall(question.lower())))
        amounts = AMOUNT.findall(question)
        if not tools:
            return {"content": "调用已结束，请查看已取得的证据。"}
        if any(word in question for word in ("明天", "预测", "实时", "今天最新")):
            return {"content": "资料库只覆盖历史课程样本，无法核实实时消息或预测结果。"}
        if observations:
            last = observations[-1]
            if last["status"] == "notice_not_found" and "中国中铁" in question and len(observations) == 1:
                return request("search_notices", {"company": "中国中铁", "keyword": "重大工程"}, 2)
            if last["status"] != "found":
                return {"content": describe(last)}
            hits = last["hits"]
            if last["total_hits"] > 1 or "列出" in question or "搜索" in question:
                options = "\n".join(f"[{x['doc_id']}] {x['title']}" for x in hits)
                return {"content": f"找到 {last['total_hits']} 条，列出前 {len(hits)} 条。请给出编号继续核对。\n{options}"}
            docs = [hits[0]["doc_id"]]
        previous_ids = list(dict.fromkeys(DOC.findall(previous.lower())))
        if not docs and previous_ids:
            ordinal = re.search(r"第([一二三四五12345])", question)
            if ordinal:
                value = ordinal[1]
                pos = int(value) - 1 if value.isdigit() else "一二三四五".index(value)
                if pos < len(previous_ids):
                    docs = [previous_ids[pos]]
                else:
                    return {"content": "请从上一轮列出的资料中选择编号。"}
            elif len(previous_ids) == 1 and (amounts or re.search("这条|它|该项目|原文|刚才|那条", question)):
                docs = previous_ids
        if len(docs) == 2:
            return request("compare_awards", dict(left_id=docs[0], right_id=docs[1]), 1)
        if docs:
            if any(word in question for word in ("查看原文", "读原文", "阅读全文", "原文第")):
                return request("read_notice", {"doc_id": docs[0]}, 1)
            args = {"doc_id": docs[0]}
            if not amounts and "列出前" in previous:
                amounts = AMOUNT.findall(earlier_question)
            if len(amounts) == 1:
                args["claimed_amount"] = amounts[0]
            return request("verify_award_amount", args, len(observations) + 1)
        if question.startswith("搜索 "):
            return request("search_notices", {"keyword": question[3:].strip()}, 1)
        for company in ("中国中铁", "中国铁建", "粤水电", "新天科技", "火星咖啡馆", "金盾股份"):
            if company in question:
                keyword = "重大工程" if "重大工程" in question else ""
                return request("search_notices", dict(company=company, keyword=keyword), 1)
        return {"content": "规则演示支持“搜索 公司或项目关键词”、资料编号和示例问题。自由问答可切换到大模型。"}


async def answer(question, engine, mode, history=None, provider=None):
    if provider is None:
        async with connect(mode) as active:
            return await answer(question, engine, mode, history, active)
    if engine not in {"rules", "model"}:
        raise ValueError("未知问答方式")
    client = RuleClient() if engine == "rules" else OpenAICompatibleClient()
    start = time.perf_counter()
    trace = await run_agent(question, provider, client, history=history,
                            system_prompt=NO_TOOLS_PROMPT if mode == "no_tools" else SYSTEM_PROMPT)
    result = asdict(trace)
    result.update(engine=engine, model=getattr(client, "model", None), mode=mode,
                  connection=getattr(provider, "info", None),
                  elapsed_ms=round((time.perf_counter() - start) * 1000))
    result["audit"] = audit_amounts(result)
    return result
