"""本地 OpenAI 兼容的「脚本化演示模型」——仅用于联调与截图，不是真实 LLM。

用途
----
没有 API Key 时，用这个测试替身验证：
  Agent 循环 → OpenAI SDK → tool_calls → 真实联网搜索 / 网页阅读 → SSE 前端
它按固定规则选工具、生成答案，不代表真实模型效果；真实作业请使用自己的 LLM_API_KEY。

运行：
  python scripts/fake_llm_server.py --port 8099
  # 另一个终端：
  $env:LLM_BASE_URL = "http://127.0.0.1:8099/v1"
  $env:LLM_API_KEY  = "local-test"
  $env:LLM_MODEL    = "scripted-demo"
  python main.py serve --port 8010
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

COMPANY_PATTERNS = [
    ("中国电子科技集团有限公司", ["中国电子科技集团有限公司", "中国电子科技集团", "中国电科"]),
    ("萤石网络", ["萤石网络", "萤石"]),
    ("海康威视", ["海康威视", "海康"]),
    ("国睿科技", ["国睿科技", "国睿"]),
    ("四创电子", ["四创电子", "四创"]),
    ("太极股份", ["太极股份", "太极"]),
]


def last_user(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def last_assistant_tool_names(messages: list[dict]) -> list[str]:
    for m in reversed(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            names = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                names.append(fn.get("name") or "")
            return names
    return []


def tool_messages(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m.get("role") == "tool"]


def find_companies(text: str) -> list[str]:
    found: list[tuple[int, str]] = []
    for canonical, names in COMPANY_PATTERNS:
        for name in names:
            idx = text.find(name)
            if idx >= 0:
                found.append((idx, canonical))
                break
    found.sort()
    out: list[str] = []
    for _, canonical in found:
        if canonical not in out:
            out.append(canonical)
    return out


def choose_graph_call(question: str) -> dict | None:
    companies = find_companies(question)
    years = re.findall(r"20\d{2}", question)
    if ("有没有" in question or "是否有" in question or "是否存在" in question) and len(companies) >= 2:
        return {"op": "exists", "company": companies[0], "party": companies[1]}

    if "关联采购" in question or "关联销售" in question or "关联租赁" in question:
        args = {"op": "related"}
        if companies:
            args["company"] = companies[0]
        if len(companies) > 1:
            args["party"] = companies[1]
        if years:
            args["years"] = years
        return args

    if ("间接控股" in question or "控股链" in question or "最终实控" in question
            or "实际控制人" in question):
        if companies:
            return {"op": "chain", "company": companies[0]}

    if ("控制的上市公司" in question or "一共几家" in question or "名单" in question):
        args = {"op": "listed"}
        if companies:
            args["group"] = companies[0]
        return args

    if "关联交易" in question and years:
        args = {"op": "related"}
        if companies:
            args["company"] = companies[0]
        if len(companies) > 1:
            args["party"] = companies[1]
        args["years"] = years
        return args
    return None


def build_web_query(question: str) -> tuple[str, str]:
    """返回 (query, site)。"""
    if "海康威视" in question and ("营业收入" in question or "净利润" in question):
        return "海康威视 2025 年报", "cninfo.com.cn"
    if "人工智能" in question:
        now = datetime.now()
        return f"人工智能 行业动态 {now.year}年{now.month}月", ""
    q = re.sub(r"[？?。！!，,、；;：:\n\r]", " ", question)
    q = re.sub(r"(请|帮我|查一下|查查|是多少|分别是|打开.*?核对|给出处|告诉我|最近)", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    if "最新" in q or "最近" in q:
        q += f" {datetime.now().year}年{datetime.now().month}月"
    return (q or question)[:100], ""


def web_source_id(text: str) -> str:
    m = re.search(r"\[(S\d+)\]", text or "")
    if m:
        return m.group(1)
    m = re.search(r"来源编号：(S\d+)", text or "")
    return m.group(1) if m else "S1"


def extract_answer_from_page(text: str) -> str:
    body = text
    if "--- 正文开始 ---" in body:
        body = body.split("--- 正文开始 ---", 1)[1]
        body = body.split("--- 正文结束 ---", 1)[0]
    paragraphs = []
    for part in re.split(r"\n{2,}", body):
        part = " ".join(part.split())
        if not part or part.startswith("#") or part.startswith("---"):
            continue
        if len(part) >= 30:
            paragraphs.append(part)
    return " ".join(paragraphs[:2])[:500]


def build_web_answer(question: str, messages: list[dict]) -> str:
    tools = tool_messages(messages)
    all_tool_text = "\n".join(str(t.get("content") or "") for t in tools)
    last_text = str(tools[-1].get("content") or "") if tools else ""
    sid = web_source_id(last_text) if tools and last_text.startswith("【网页阅读】") else "S1"
    if not tools:
        sid = "S1"

    if "海康威视" in question and "92,507,796,069.94" in all_tool_text:
        return (
            "**结论**：海康威视 2025 年实现营业收入 **925.08 亿元**，"
            "归属于上市公司股东的净利润 **141.95 亿元**，营收基本持平、归母净利润同比增长。\n\n"
            "| 指标 | 2025 年金额 | 同比 |\n"
            "| --- | ---: | ---: |\n"
            "| 营业收入 | 92,507,796,069.94 元 | +0.01% |\n"
            "| 归母净利润 | 14,195,371,894.42 元 | +18.52% |\n\n"
            "数据来自《海康威视 2025 年年度报告》的“主要会计数据和财务指标”部分（PDF 第 9 页）。"
            f"[{sid}]"
        )

    if last_text.startswith("【网页阅读】"):
        snippet = extract_answer_from_page(last_text)
        title = last_text.splitlines()[0].replace("【网页阅读】", "").strip()[:80]
        if snippet:
            return f"已打开来源 [{sid}]（{title}）。根据网页正文：{snippet} [{sid}]"
        return f"已打开来源 [{sid}]（{title}），但正文中没有提取到足够内容。 [{sid}]"

    if tools and last_text.startswith("【联网搜索"):
        src = web_source_id(last_text)
        lines = [line.strip() for line in last_text.splitlines() if line.strip()]
        snippets = [line for line in lines if line.startswith("摘要：")]
        if snippets:
            return f"已搜索到相关公开结果。{snippets[0].replace('摘要：', '')[:260]} [{src}]"
        return f"已搜索到相关公开结果 [{src}]。"

    return "已完成本次检索，但没有从工具返回中提取到足够证据。"


def build_graph_answer(question: str, messages: list[dict]) -> str:
    tools = tool_messages(messages)
    text = str(tools[-1].get("content") or "") if tools else ""
    if "没有：" in text or "不存在任何方向的直接边" in text:
        if "国睿科技" in question and "四创电子" in question:
            return ("没有。年报图谱显示，国睿科技与四创电子之间不存在任何方向的直接边，"
                    "即没有直接控股或关联交易关系。")
        return "没有查到直接关系。基于图谱的结构化结果，两者之间不存在任何方向的直接边。"
    if "控股链" in text:
        if "萤石网络" in question:
            return ("萤石网络的直接控股股东是海康威视，继续向上穿透为中电海康集团有限公司、"
                    "中国电子科技集团有限公司，完整控股链最长 3 跳。"
                    "年报图谱证据：海康威视 → 萤石网络（2025 年，第 5 页）、"
                    "中电海康集团 → 海康威视（2025 年，第 7 页）、"
                    "中国电科 → 中电海康集团（集团层为人工核对，年份/页码未标注）。")
        first_lines = [line for line in text.splitlines() if line.strip() and line[0].isdigit()]
        return "年报图谱给出的最长控股链：" + ("；".join(first_lines[:3]) or "详见工具结果。")
    if "上市公司名单" in text:
        return ("中国电子科技集团有限公司控制的上市公司共 18 家；"
                "2023、2024、2025 三年名单数量一致，没有变化。")
    if "关联交易" in text:
        m = re.search(r"RELATED_(SALE|PURCHASE|LEASE).*?（(\d{4})，第(\d+)页，金额 ([\d,]+\.\d{2}) 元",
                      text)
        if m:
            kind_map = {"SALE": "关联销售", "PURCHASE": "关联采购", "LEASE": "关联租赁"}
            kind = {"采购": "PURCHASE", "销售": "SALE", "租赁": "LEASE"}
            want = None
            for key, rel in kind.items():
                if key in question:
                    want = rel
            lines = re.findall(
                r"RELATED_(SALE|PURCHASE|LEASE).*?（(\d{4})，第(\d+)页，金额 ([\d,]+\.\d{2}) 元",
                text,
            )
            chosen = [x for x in lines if not want or x[0] == want]
            if not chosen:
                chosen = lines
            parts = [f"{kind_map.get(rel, rel)} {amount} 元（{year} 年，第 {page} 页）"
                     for rel, year, page, amount in chosen]
            if parts:
                return "年报图谱中的对应记录：" + "；".join(parts) + "。"
    return "年报图谱查询结果：\n" + text


def make_final(question: str, messages: list[dict], tools_available: bool) -> str:
    if not tools_available:
        return "已达到工具调用步数上限，以下是已有信息：\n" + (
            str(tool_messages(messages)[-1].get("content") or "")[:600]
            if tool_messages(messages) else "没有可用信息。"
        )
    if re.search(r"【年报图谱", str(tool_messages(messages)[-1].get("content") or "")):
        return build_graph_answer(question, messages)
    return build_web_answer(question, messages)


def tool_call_response(model: str, name: str, args: dict) -> dict:
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_" + uuid.uuid4().hex[:10],
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def final_response(model: str, content: str) -> dict:
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180},
    }


def decide(messages: list[dict], tools_available: bool, model: str) -> dict:
    question = last_user(messages)
    if not tools_available:
        return final_response(model, make_final(question, messages, tools_available))

    tools = tool_messages(messages)
    if tools:
        last_tool_name = (last_assistant_tool_names(messages) or [""])[-1]
        if last_tool_name == "web_search":
            # 搜索后打开第一条来源；如果没搜到东西就直接收尾
            sid = web_source_id(str(tools[-1].get("content") or ""))
            if sid:
                focus = ""
                if "海康威视" in question and ("营业收入" in question or "净利润" in question):
                    focus = "营业收入 净利润 主要会计数据"
                else:
                    focus = question[:120]
                return tool_call_response(model, "open_url", {"url": f"[{sid}]",
                                                               "focus": focus})
        return final_response(model, make_final(question, messages, tools_available))

    graph_call = choose_graph_call(question)
    if graph_call:
        return tool_call_response(model, "query_kg", graph_call)
    query, site = build_web_query(question)
    args = {"query": query, "max_results": 5}
    if site:
        args["site"] = site
    return tool_call_response(model, "web_search", args)


class Handler(BaseHTTPRequestHandler):
    server_version = "ScriptedOpenAI/1.0"

    def log_message(self, fmt, *args):
        # 保持终端安静；需要排障时再打开
        return

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in {"/health", "/v1/models"}:
            if self.path == "/v1/models":
                self._json({"object": "list", "data": [
                    {"id": "scripted-demo", "object": "model", "created": int(time.time()),
                     "owned_by": "local-test-double"}]})
            else:
                self._json({"ok": True, "mode": "scripted-demo"})
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path.rstrip("/") not in {"/v1/chat/completions", "/chat/completions"}:
            self._json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as e:
            self._json({"error": f"bad request: {e}"}, 400)
            return

        messages = body.get("messages") or []
        tools_available = bool(body.get("tools"))
        model = body.get("model") or "scripted-demo"
        response = decide(messages, tools_available, model)
        # 给前端日志一个可识别的标记，便于知道这是测试替身
        self.send_response(200)
        data = json.dumps(response, ensure_ascii=False).encode("utf-8")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Scripted-Model", "1")
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="脚本化 OpenAI 兼容测试模型（非真实 LLM）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("=" * 72)
    print("脚本化演示模型（测试替身）已启动，仅用于验证 Agent 链路。")
    print("它不等于真实 LLM 效果；真实作业请配置自己的 LLM_API_KEY。")
    print(f"LLM_BASE_URL=http://{args.host}:{args.port}/v1")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
