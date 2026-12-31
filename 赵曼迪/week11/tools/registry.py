"""9 个工具的 schema 与统一 dispatch。一处定义，循环和网页都只认这里。"""
from __future__ import annotations

import json
import time

import config
from . import calc, units
from . import model_tools, memory_tools, testcase_tools
from .web_search import web_search


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required,
                       "additionalProperties": False}}}


TOOL_SPECS = [
    _fn("classify_title",
        "week6 BERT 标题分类：给新闻/公告标题分到金融、产业、宏观、噪音 4 组及 15 个细类，"
        "并返回相关性、置信度、建议队列 research/review/drop。只对短标题可靠。",
        {"title": {"type": "string", "description": "新闻或公告标题，不能为空"},
         "conf_threshold": {"type": "number", "description": "低于它且有相关性时队列为 review，默认 0.8"}},
        ["title"]),
    _fn("extract_events",
        "week7 事件抽取：从公告/新闻正文中抽取事件类型、触发词及论元（角色、文本、起止位置）。"
        "默认 BERT-CRF；backend=linear 可用于对照。适合短公告句，超长会截断。",
        {"text": {"type": "string", "description": "待抽取的公告正文或句子"},
         "backend": {"type": "string", "enum": ["crf", "linear"], "description": "默认 crf"}},
        ["text"]),
    _fn("match_text",
        "week8 文本匹配/候选排序。给一个 query 和候选句子列表，返回最相关的 top_k 及是/否分数。"
        "默认 hybrid：BiEncoder+BM25 多路召回→RRF→CrossEncoder精排；也可指定 cross/bi/bm25。"
        "它是在 AFQMC 问句数据上训练的，只作语义参考，不是事实核验。",
        {"query": {"type": "string", "description": "参照问题/查询句"},
         "candidates": {"type": "array", "items": {"type": "string"}, "description": "1 条或多条候选文本"},
         "top_k": {"type": "integer", "description": "返回前几条，默认 3"},
         "backend": {"type": "string", "enum": ["hybrid", "cross", "bi", "bm25"], "description": "默认 hybrid"}},
        ["query", "candidates"]),
    _fn("calculate", "安全计算数学表达式：+ - * / // % **、括号及 sqrt/abs/round/floor/ceil/min/max。",
        {"expression": {"type": "string", "description": "数学表达式，如 (12.5+7.5)*3"}}, ["expression"]),
    _fn("percentage", "求 part 占 whole 的百分比（whole 不能为 0）。",
        {"part": {"type": "number"}, "whole": {"type": "number"}}, ["part", "whole"]),
    _fn("convert_unit", "单位换算，支持长度、质量、温度，也认常见中文单位名。",
        {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
        ["value", "from_unit", "to_unit"]),
    _fn("search_public_web", "联网搜索公开网页，返回标题、站点、日期、链接、摘要。适合时效信息；"
        "不要拿它替代公告原文事实。没有 Key 时原实现会回退 Bing；失败会明确返回错误。",
        {"query": {"type": "string", "description": "精简的搜索关键词"},
         "top_k": {"type": "integer", "description": "条数 1~10，默认 5"},
         "provider": {"type": "string", "description": "可选搜索源；留空自动选择"}},
        ["query"]),
    _fn("memory_search", "查长期记忆（用户偏好、以前的决定、事实）。找以前记过的东西才用它；"
        "查本轮对话用当前上下文，查不到不等于没说过。",
        {"query": {"type": "string"}, "limit": {"type": "integer", "description": "默认 5"}}, ["query"]),
    _fn("memory_write", "把用户明确要求记住的长期偏好、决定、事实或任务写入长期记忆。"
        "用户对已生成的测试用例提出以后要沿用的修改规则（“下次按这个方式写/以后不要…”）也属于长期偏好，"
        "用 kind=preference、key=pref.testcase.<主题>（如 granularity/priority/test_types/title_style）写入；"
        "不要写一次性上下文、模型猜测或敏感凭据。source 由环境自动填。",
        {"kind": {"type": "string", "enum": ["preference", "decision", "fact", "task"]},
         "key": {"type": "string", "description": "简短稳定的键，如 pref.unit"},
         "text": {"type": "string", "description": "要记住的内容"},
         "confidence": {"type": "number", "description": "0~1，默认 0.8"}},
        ["kind", "key", "text"]),
    _fn("inspect_testcase_template",
        "读取用户上传的 .xlsx 测试用例模板结构：工作表、表头列、下拉选项、已有行数、填写说明。"
        "模板来源优先级：① 本轮/之前上传的 .xlsx 模板（用其 attachment_id）；② 没上传模板时，template_id 留空或传 default，"
        "自动读取 harness 自带 templates\\测试用例模板.xlsx。用户说“根据模板生成测试用例”但没附 Excel 模板时直接用默认模板，不要反问。",
        {"template_id": {"type": "string", "description": "可选：已上传模板的 attachment_id；省略或 default = harness 自带默认模板"}},
        []),
    _fn("write_testcase_file",
        "把按需求生成的测试用例写入 .xlsx 模板副本并另存到测试用例输出目录，不覆盖输入模板。"
        f"output_dir 可由用户指定任意本机目录（如 C:\\Users\\...\\Desktop、D:\\报告；也接受“桌面”/“默认目录”）；省略时默认 {config.TESTCASE_OUTPUT_ROOT}。"
        "template_id 可省略/default：使用 harness 自带 templates\\测试用例模板.xlsx；用户没上传 Excel 模板但要求按模板生成时直接省略。"
        "生成需求测试用例时：先读需求/模板，生成案例数组调用本工具，然后向用户报告返回的实际路径和写入条数。"
        "cases 每条都要有 title、steps、expected；其他字段尽量补全：case_id/module/feature/test_type（功能测试/界面测试/业务规则/数据一致性/权限测试/异常测试/回归测试/兼容性测试）/priority(P0-P3)/precondition/test_data/requirement(需求来源)/note(备注/【待确认】)。"
        "未知/矛盾业务规则不要编造，标【待确认】。actual_result 留空，status 通常待执行。",
        {"template_id": {"type": "string", "description": "可选：上传的 .xlsx 模板附件 id；省略/default = harness 默认模板"},
         "output_dir": {"type": "string", "description": "用户指定的任意输出目录；可用绝对路径或“桌面”；省略=默认测试用例目录，相对路径基于项目根"},
         "filename": {"type": "string", "description": "输出 .xlsx 文件名；省略自动生成时间戳名"},
         "cases": {"type": "array", "description": "测试用例数组", "items": {
             "type": "object", "properties": {
                 "case_id": {"type": "string"}, "module": {"type": "string"}, "feature": {"type": "string"},
                 "title": {"type": "string"}, "test_type": {"type": "string"}, "priority": {"type": "string"},
                 "precondition": {"type": "string"}, "test_data": {"type": "string"},
                 "steps": {"type": "string", "description": "步骤用 1) 2) 换行"},
                 "expected": {"type": "string", "description": "对应步骤的预期，用 1) 2) 换行"},
                 "requirement": {"type": "string", "description": "需求章节/条款/原文短句"},
                 "note": {"type": "string"}, "actual_result": {"type": "string"}, "status": {"type": "string"}},
             "required": ["title", "steps", "expected"]}},
         "coverage": {"type": "array", "description": "可选：需求覆盖矩阵行", "items": {
             "type": "object", "properties": {
                 "requirement_id": {"type": "string"}, "summary": {"type": "string"},
                 "case_ids": {"type": "string"}, "status": {"type": "string"},
                 "note": {"type": "string"}}}}},
        ["cases"]),
    _fn("read_attachment_text",
        "分段读取已上传文档/图片 OCR 的提取文本；需求文档被截断或很长时用来继续读后续片段。",
        {"attachment_id": {"type": "string"}, "start": {"type": "integer", "description": "起始字符，默认 0"},
         "max_chars": {"type": "integer", "description": "最多读取字符，默认 8000，最大 18000"}},
        ["attachment_id"]),
]

TOOL_IMPLS = {
    "classify_title": model_tools.classify_title_tool,
    "extract_events": model_tools.extract_events_tool,
    "match_text": model_tools.match_text_tool,
    "calculate": calc.calculate,
    "percentage": calc.percentage,
    "convert_unit": units.convert_unit,
    "search_public_web": model_tools.search_public_web_tool,
    "memory_search": memory_tools.memory_search_tool,
    "memory_write": memory_tools.memory_write_tool,
    "inspect_testcase_template": testcase_tools.inspect_testcase_template,
    "write_testcase_file": testcase_tools.write_testcase_file,
    "read_attachment_text": testcase_tools.read_attachment_text,
}


def get_python_schema() -> list[dict]:
    return TOOL_SPECS


def tool_names() -> list[str]:
    return [x["function"]["name"] for x in TOOL_SPECS]


def dispatch(name: str, args: dict | None) -> dict:
    """永远返回统一字典、永不向外抛异常（工具失败成为模型可读的观察）。"""
    t0 = time.perf_counter()
    def _elapsed():
        return int((time.perf_counter() - t0) * 1000)
    def _fail(text, etype="exec_error", data=None):
        return {"ok": False, "content": text, "error_type": etype,
                "latency_ms": _elapsed(), "data": data}
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return _fail(f"未知工具：{name}。可用工具：{', '.join(TOOL_IMPLS)}", "param")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return _fail("工具参数必须是 JSON 对象。", "param")
    try:
        out = impl(**args)
        if not isinstance(out, dict) or "ok" not in out:
            out = {"ok": True, "content": str(out), "error_type": None, "data": None}
        out.setdefault("error_type", None if out.get("ok") else "exec_error")
        out.setdefault("data", None)
        out.setdefault("latency_ms", _elapsed())
        return out
    except TypeError as e:
        return _fail(f"参数不匹配：{e}", "param")
    except Exception as e:
        return _fail(f"工具执行异常：{type(e).__name__}: {e}", "exec_error")


def schemas_for_ui() -> list[dict]:
    return [{"name": s["function"]["name"], "description": s["function"]["description"],
             "parameters": s["function"]["parameters"]} for s in TOOL_SPECS]
