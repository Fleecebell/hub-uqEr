"""完整篇章工具。保留精选摘录模式的两个原工具。"""
import copy
from decimal import Decimal, localcontext

from .tools import DEFAULT_CORPUS, NoticeProvider, NoticeStore, SPECS, _string, format_yuan

ARTICLES = DEFAULT_CORPUS.with_name("articles.jsonl")


def spec(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False},
    }}


class Library(NoticeProvider):
    def __init__(self):
        super().__init__(NoticeStore(ARTICLES))
        self.functions.update(read_notice=self.read_notice, compare_awards=self.compare_awards)

    def openai_tools(self):
        specs = copy.deepcopy(SPECS)
        specs[0]["function"]["parameters"]["properties"]["offset"] = {
            "type": "integer", "minimum": 0, "description": "跳过已展示的条数"}
        specs.extend([
            spec("read_notice", "分页查看指定资料的原文。下一页使用 next_start，位置从零计。",
                 {"doc_id": {"type": "string"}, "start": {"type": "integer", "minimum": 0}}, ["doc_id"]),
            spec("compare_awards", "比较两份资料的中标金额，返回差额（元）和双方证据。相等时 larger 为空。",
                 {"left_id": {"type": "string"}, "right_id": {"type": "string"}}, ["left_id", "right_id"]),
        ])
        return specs

    def read_notice(self, doc_id, start=0):
        doc_id = _string(doc_id, "doc_id", 32).lower()
        notice = self.store.notices.get(doc_id)
        if notice is None:
            return {"status": "notice_not_found", "message": "编号不存在，请先搜索。"}
        if type(start) is not int or not 0 <= start < len(notice.text):
            raise ValueError("start 应为原文范围内的字符位置，首页从 0 开始。")
        end = min(start + 800, len(notice.text))
        return {"status": "page", "source": notice.source(), "text": notice.text[start:end],
                "start": start, "total_chars": len(notice.text),
                "next_start": end if end < len(notice.text) else None}

    def compare_awards(self, left_id, right_id):
        rows = [self.verify_award_amount(key) for key in (left_id, right_id)]
        if any(row["status"] != "reported_amount" for row in rows):
            return {"status": "cannot_compare", "items": rows,
                    "message": "至少一篇缺少唯一可核对金额，请查看原文或确认项目。"}
        left, right = [Decimal(row["evidence"]["amount_yuan"]) for row in rows]
        larger = None
        if left != right:
            larger = rows[0 if left > right else 1]["source"]["doc_id"]
        with localcontext() as context:
            context.prec = 48
            difference = format_yuan(abs(left - right))
        return {"status": "compared", "items": rows, "larger": larger,
                "approximate": any(row["evidence"]["approximate"] for row in rows),
                "difference_yuan": difference}
