"""本地资料库与两个 Function Calling 工具。"""

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .amounts import collect_evidence, format_yuan, parse_claim

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "notices.jsonl"


@dataclass(frozen=True)
class Notice:
    doc_id: str
    source_id: str
    title: str
    text: str
    source_start: int

    def source(self) -> dict:
        return {"doc_id": self.doc_id, "source_id": self.source_id, "title": self.title}


def _normalize(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold()
        if char.isalnum()
    )


class NoticeStore:
    def __init__(self, path: Path = DEFAULT_CORPUS):
        self.notices = {}
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    notice = Notice(**json.loads(line))
                    if notice.doc_id in self.notices:
                        raise ValueError(f"资料编号重复：{notice.doc_id}")
                    self.notices[notice.doc_id] = notice

    def search(self, company: str, keyword: str, top_k: int) -> list[dict]:
        terms = [
            term for word in re.split(r"[\s,，、]+", keyword)
            if (term := _normalize(word))
        ]
        company = _normalize(company)
        hits = []
        for notice in self.notices.values():
            title = _normalize(notice.title)
            body = _normalize(notice.text)
            if company and company not in title and company not in body:
                continue
            matches = sum(term in title or term in body for term in terms)
            if terms and matches == 0:
                continue
            score = (
                matches,
                sum(term in title for term in terms),
                bool(company and company in title),
            )
            hits.append((score, notice))
        hits.sort(key=lambda hit: hit[0], reverse=True)
        return [
            {**notice.source(), "excerpt": notice.text[:100]}
            for _, notice in hits[:top_k]
        ]


SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_notices",
            "description": (
                "用公司简称和/或项目关键词搜索历史中标资料。"
                "没有资料编号时先搜索。关键词简短，可用空格分隔。"
                "不要把用户声称的金额用作搜索词，否则数字写错时可能找不到原文。"
                "结果里的 doc_id 可用于核对金额。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "例如 中国中铁"},
                    "keyword": {"type": "string", "description": "例如 重大工程，支持空格分词"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_award_amount",
            "description": (
                "依据指定资料的原文核对单笔人民币中标金额。doc_id 取自搜索结果"
                "或用户明确给出的编号。要核对金额时原样传 claimed_amount，"
                "只问原文中标金额时省略 claimed_amount。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "本地资料编号，例如 notice-01"},
                    "claimed_amount": {
                        "type": "string",
                        "description": "单个带单位的金额，例如 548.6亿元 或 5468000万元",
                    },
                },
                "required": ["doc_id"],
                "additionalProperties": False,
            },
        },
    },
]


def _string(value, field: str, limit: int) -> str:
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"{field} 必须是长度不超过 {limit} 的字符串。")
    return value.strip()


class NoticeProvider:
    """复用 Week 9 Provider 契约，业务数据通过 content 回填。"""

    name = "function_call"

    def __init__(self, store: NoticeStore):
        self.store = store
        self.functions = {
            "search_notices": self.search_notices,
            "verify_award_amount": self.verify_award_amount,
        }

    def openai_tools(self) -> list[dict]:
        return SPECS

    def search_notices(self, company="", keyword="", top_k=3, offset=0) -> dict:
        company = _string(company, "company", 80)
        keyword = _string(keyword, "keyword", 160)
        if not _normalize(company) and not _normalize(keyword):
            raise ValueError("请至少提供公司名称或项目关键词。")
        if type(top_k) is not int or not 1 <= top_k <= 5:
            raise ValueError("top_k 必须是 1 到 5 的整数。")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset 应为非负整数。")
        ranked = self.store.search(company, keyword, len(self.store.notices))
        hits = ranked[offset:offset + top_k]
        if not hits:
            return {
                "status": "no_results",
                "message": "当前样本未找到匹配资料。可以缩短项目关键词，或请用户确认公司简称。",
                "hits": [], "total_hits": len(ranked), "offset": offset,
            }
        return {"status": "found", "hits": hits, "total_hits": len(ranked), "offset": offset,
                "has_more": offset + len(hits) < len(ranked)}

    def verify_award_amount(self, doc_id, claimed_amount=None) -> dict:
        doc_id = _string(doc_id, "doc_id", 32).lower()
        if not doc_id:
            raise ValueError("doc_id 不能为空。")
        notice = self.store.notices.get(doc_id)
        if notice is None:
            return {
                "status": "notice_not_found",
                "doc_id": doc_id,
                "message": "资料编号不存在。请先按公司名或项目关键词搜索。",
            }

        claim = None
        if claimed_amount is not None:
            claimed_amount = _string(claimed_amount, "claimed_amount", 80)
            claim = parse_claim(claimed_amount)
        details = {
            "source": notice.source(),
            "claimed_amount": claimed_amount,
            "claimed_yuan": format_yuan(claim) if claim is not None else None,
        }
        evidence = collect_evidence(notice.text)
        if not evidence:
            return {
                **details, "status": "insufficient_evidence",
                "message": "原文中没有可识别的单笔人民币中标金额。",
            }
        if len(evidence) > 1:
            return {
                **details, "status": "ambiguous", "candidate_count": len(evidence),
                "message": "原文中有多个不同中标金额，请先明确对应项目。",
                "candidates": [item.as_data(notice.source_start) for item in evidence[:3]],
            }

        item = evidence[0]
        if claim is None:
            status = "reported_amount"
        elif claim == item.amount_yuan:
            status = "match"
        else:
            status = "conflict"
        return {**details, "status": status, "evidence": item.as_data(notice.source_start)}

    async def call(self, tool_name: str, args: dict) -> dict:
        start = time.perf_counter()
        try:
            if tool_name not in self.functions:
                raise ValueError(f"工具名不可用：{tool_name}")
            if not isinstance(args, dict):
                raise ValueError("工具参数必须是 JSON 对象。")
            data = self.functions[tool_name](**args)
            error_type = (
                "empty" if data["status"] in
                {"no_results", "notice_not_found", "insufficient_evidence", "cannot_compare"}
                else None
            )
        except (TypeError, ValueError) as exc:
            data = {"status": "invalid_arguments", "message": str(exc)}
            error_type = "exec_error"
        return {
            "ok": error_type is None,
            "content": json.dumps(data, ensure_ascii=False),
            "error_type": error_type,
            "latency_ms": round((time.perf_counter() - start) * 1000),
        }
