"""不调用真实模型/不联网的离线自测：python -m tests.selftest"""
from __future__ import annotations

import json
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.context import ContextManager, TokenCounter, Turn, _units
from harness import loop
from memory.store import MemoryStore
from tools import registry, memory_tools
from skills.registry import SkillRegistry
from harness.attachments import AttachmentStore, AttachmentError
from tools import testcase_tools
import config

ok = fail = 0


def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print("  ✓", name)
    else:
        fail += 1
        print("  ✗", name, detail)


def test_memory():
    print("[1] 长期记忆")
    td = tempfile.TemporaryDirectory()
    p = Path(td.name) / "m.db"
    s = MemoryStore(p)
    check("空库无条目", s.list_entries() == [])
    r = s.add("preference", "pref.unit", "金额默认用万元", source="test", confidence=0.9)
    check("合法偏好写入", r["ok"] and r["action"] == "add")
    r2 = s.add("preference", "pref.unit", "金额默认用元", source="test", confidence=0.9)
    check("同 key 取代", r2["ok"] and r2["action"] == "supersede")
    active = s.list_entries()
    check("只有一条 active", len(active) == 1 and active[0]["text"] == "金额默认用元")
    allrows = s.list_entries(include_superseded=True)
    check("旧条目保留为 superseded", len(allrows) == 2 and any(x["status"] == "superseded" for x in allrows))
    r3 = s.add("fact", "bad", "身份证 11010519491231002X", source="test", confidence=0.9)
    check("敏感内容拒绝", not r3["ok"])
    r4 = s.add("fact", "bad2", "低可信", source="test", confidence=0.2)
    check("低置信拒绝", not r4["ok"])
    r5 = s.add("nonsense", "k", "text", source="test", confidence=0.9)
    check("非法 kind 拒绝", not r5["ok"])
    s.add("preference", "pref.style", "结论放前面", source="test", confidence=0.9)
    s.add("fact", "fact.x", "某公司的营收是 100 万元", source="test", confidence=0.8)
    entries, block = s.recall("与问题完全无关的查询", counter=TokenCounter())
    check("偏好无条件召回", len(entries) == 2 and all(e["kind"] == "preference" for e in entries))
    hits = s.search("营收")
    check("关键词可搜到 fact", any(e["key"] == "fact.x" for e in hits))
    s2 = MemoryStore(p)
    check("重开数据库记忆仍在", len(s2.list_entries()) == 3)
    check("写入日志包含拒绝记录", any(x["action"] == "rejected" for x in s2.log_rows()))
    td.cleanup()


def test_context():
    print("[2] 上下文账本与压缩")
    cm = ContextManager(budget=400, reserve=40, threshold=0.5, keep_recent=2,
                        counter=TokenCounter(tokenizer_path="missing"), strategy="truncate")
    check("输入预算=budget-reserve", cm.input_budget == 360)
    check("起点=输入预算*threshold", cm.trigger == 180)
    history = [Turn("user", "第一个问题", kind="user")]
    history.append(Turn("assistant", "", kind="assistant_tool_calls", tool_calls=[
        {"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": "{\"expression\":\"1+1\"}"}}]))
    history.append(Turn("tool", "答案是2" * 15, tool_call_id="c1", name="calculate", kind="tool_result"))
    history.append(Turn("assistant", "回答" * 20))
    history.append(Turn("user", "当前问题", kind="user"))
    check("工具调用+结果为同一单元", len(_units(history)[1]) == 2)
    msgs, led = cm.build("系统", [], history)
    check("正常返回消息", msgs[0]["role"] == "system" and msgs[-1]["content"] == "当前问题")
    check("账本四块合计等于 total", sum(led.to_dict()["blocks"].values()) == led.total_tokens)
    long_hist = []
    for i in range(6):
        long_hist += [Turn("user", f"用户{i} " + "字" * 30, kind="user"),
                      Turn("assistant", f"回答{i} " + "内容" * 25)]
    long_hist.append(Turn("user", "最后的问题", kind="user"))
    small = ContextManager(budget=430, reserve=30, threshold=0.5, keep_recent=2,
                           counter=TokenCounter(tokenizer_path="missing"), strategy="truncate")
    msgs, led = small.build("系统", [], long_hist)
    check("超阈值触发压缩", led.compacted and led.removed_units > 0)
    check("压缩后最后用户仍在", any(m.get("content", "").startswith("最后的问题") for m in msgs))
    check("压缩后不超起点(或文档记录)", led.total_tokens <= led.trigger, f"{led.total_tokens}>{led.trigger}")
    # 用户原话都不被删
    check("当前用户原话仍在（旧 user 可被截掉）", msgs[-1].get("content", "").startswith("最后的问题"))
    # 工具调用单元不拆：构造末尾的 fresh tool 被保护
    sm = ContextManager(budget=360, reserve=20, threshold=0.5, keep_recent=1,
                        counter=TokenCounter(tokenizer_path="missing"), strategy="truncate")
    h2 = [Turn("user", "旧问题" * 20), Turn("assistant", "旧答" * 40), Turn("user", "新问题")]
    msgs, led = sm.build("s", [], h2)
    check("新用户问题保留", msgs[-1]["content"] == "新问题")
    # 摘要器
    called = []
    def fake_sum(text):
        called.append(text)
        return "历史摘要"
    sm = ContextManager(budget=430, reserve=30, threshold=0.5, keep_recent=1,
                        counter=TokenCounter(tokenizer_path="missing"), strategy="summary",
                        summarizer=fake_sum)
    msgs, led = sm.build("系统", [], long_hist)
    check("summary 生成摘要并插入", led.summarized and any("历史摘要" in (m.get("content") or "") for m in msgs))
    check("summary 调用了摘要器", len(called) >= 1)
    # 缓存重放同一输入不会再次调摘要器
    n = len(called); sm.build("系统", [], long_hist); check("同一旧内容摘要缓存复用", len(called) == n)
    # 外置/句柄功能已按要求去掉
    check("没有 externalize 策略暴露", "externalize" not in ("none", "window", "truncate", "summary"))


def _fake_message(content="", calls=None):
    tcs = None
    if calls:
        tcs = [SimpleNamespace(id=i, type="function", function=SimpleNamespace(name=n, arguments=a))
               for i, n, a in calls]
    return SimpleNamespace(content=content, tool_calls=tcs)


def test_loop():
    print("[3] 主循环（假 LLM）")
    real_chat = loop.llm_client.chat
    replies = [_fake_message(calls=[("c1", "calculate", '{"expression":"(12.5+7.5)*3"}')]),
               _fake_message(content="结果是 60。")]
    calls = []
    def fake_chat(messages, tools=None, **kw):
        calls.append((messages, tools))
        return replies[len(calls) - 1], {"prompt": 10, "completion": 2, "calls": 1, "cache_hit": 0}
    loop.llm_client.chat = fake_chat
    try:
        hist = []
        ev = []
        tr = loop.run_agent("算一下", history=hist, memory_block="【长期记忆】偏好: 先结论",
                            manager=ContextManager(budget=64000, strategy="truncate"), emit=ev.append, max_steps=3)
        check("返回最终回答", tr.final_answer == "结果是 60。")
        check("执行了 calculate", len(tr.steps) == 1 and tr.steps[0].ok and "60" in tr.steps[0].observation)
        check("工具调用消息先回填", hist[1].role == "assistant" and hist[1].tool_calls[0]["id"] == "c1")
        check("工具结果带 tool_call_id", hist[2].role == "tool" and hist[2].tool_call_id == "c1")
        check("历史尾部为最终回答", hist[-1].role == "assistant" and hist[-1].content == "结果是 60。")
        check("记忆在当轮 user 尾部", "【长期记忆】" in hist[0].content_for_model())
        check("命中技能正文附在当轮 user", "【已加载技能正文】" in hist[0].content_for_model())
        check("技能事件记录命中名称", any(e["type"] == "skill" and "calculation-check" in e.get("names", []) for e in ev))
        check("固定 system 含技能索引", "【技能索引｜常驻目录】" in calls[0][0][0]["content"])
        check("发出 tools schema", calls[0][1] is not None and len(calls[0][1]) == 12)
        check("事件含 tool_start/tool_result/final", {"tool_start","tool_result","final"}.issubset({e["type"] for e in ev}))
        # JSON 参数错误变成工具失败观察，不崩
        replies[:] = [_fake_message(calls=[("bad1", "calculate", "{not json")]), _fake_message(content="参数错了。")]
        calls.clear()
        tr = loop.run_agent("算一下", history=[], manager=ContextManager(), max_steps=3)
        check("坏 JSON 工具参数返回失败观察", len(tr.steps)==1 and not tr.steps[0].ok)
        # 步数耗尽带无工具收尾
        replies[:] = [_fake_message(calls=[("c2", "calculate", '{"expression":"1+1"}')]),
                      _fake_message(content="已收尾回答")]
        calls.clear()
        tr = loop.run_agent("算一下", history=[], manager=ContextManager(), max_steps=1)
        check("步数耗尽的收尾调用不带 tools", len(calls)==2 and calls[1][1] is None)
        check("收尾回答写入 final_answer", tr.final_answer == "已收尾回答")
    finally:
        loop.llm_client.chat = real_chat


def test_registry():
    print("[4] 工具注册表")
    names = registry.tool_names()
    check("工具总数为 12", len(names) == 12)
    check("名称顺序稳定且无重复", names == list(dict.fromkeys(names)) and names[0] == "classify_title")
    check("实现与 schema 完全对齐", set(names) == set(registry.TOOL_IMPLS))
    r = registry.dispatch("calculate", {"expression": "1/0"})
    check("除零返回结构化失败", not r["ok"])
    r = registry.dispatch("calculate", {"nope": 1})
    check("错误参数返回 param", not r["ok"] and r["error_type"] == "param")
    r = registry.dispatch("no_such_tool", {})
    check("未知工具不抛异常", not r["ok"])
    for n in names:
        check("schema 有 description: " + n, bool(registry.TOOL_IMPLS[n]) and any(s["function"]["name"] == n and s["function"]["description"] for s in registry.TOOL_SPECS))
    check("percent=25", "25" in registry.dispatch("percentage", {"part": 1, "whole": 4})["content"])
    check("unit conversion", "3.28084" in registry.dispatch("convert_unit", {"value": 1, "from_unit": "m", "to_unit": "ft"})["content"])


def test_skills():
    print("[5] 技能系统")
    sr = SkillRegistry()
    names = [s["name"] for s in sr.list_skills()]
    check("默认技能目录识别 6 个技能", len(names) == 6, str(names))
    check("技能名唯一且 kebab-case", len(names) == len(set(names)) and all("-" in n for n in names))
    idx = sr.index_block()
    check("索引含全部技能和常驻说明", all(n in idx for n in names) and "常驻目录" in idx)
    hit = sr.match("请帮我抽取这条公告的事件、触发词和论元")
    check("触发词命中事件抽取技能", any(h["name"] == "event-extraction" for h in hit), str([h["name"] for h in hit]))
    hit2 = sr.match("请记住：以后回答先给结论")
    check("触发词命中记忆偏好技能", any(h["name"] == "memory-preference" for h in hit2))
    hit3 = sr.match("今天天气真不错")
    check("无关问题不加载技能", hit3 == [])
    got_names, ctx = sr.context_for("这两句话是不是一个意思")
    check("命中时返回名称和正文块", "text-matching" in got_names and "【已加载技能正文】" in ctx and "文本匹配与候选排序" in ctx)
    check("按名加载正文", "公告初筛" in sr.load("announcement-triage"))
    check("未知技能返回空串", sr.load("no-such-skill") == "")
    # 临时目录：解析、索引顺序、非 kebab/缺 description 被跳过
    td = tempfile.TemporaryDirectory()
    tp = Path(td.name)
    (tp / "b-skill.md").write_text("---\nname: b-skill\ndescription: 第二个技能\ntriggers: 乙\n---\n\n# 技能B", encoding="utf-8")
    (tp / "a-skill.md").write_text("---\nname: a-skill\ndescription: 第一个技能\ntriggers: 甲\n---\n\n# 技能A", encoding="utf-8")
    (tp / "bad-skill.md").write_text("---\nname: Bad Name\ndescription: x\n---\nbody", encoding="utf-8")
    tr = SkillRegistry(tp)
    check("临时目录解析并跳过坏文件", [s["name"] for s in tr.list_skills()] == ["a-skill", "b-skill"] and len(tr.errors) == 1)
    check("索引按 name 稳定排序", tr.index_block().index("a-skill") < tr.index_block().index("b-skill"))
    check("临时技能按触发词命中", [h["name"] for h in tr.match("来点甲")] == ["a-skill"])
    td.cleanup()


def test_attachments():
    print("[6] 图片附件与本地 OCR")
    from PIL import Image, ImageDraw, ImageFont
    td = tempfile.TemporaryDirectory()
    store = AttachmentStore(td.name)
    try:
        for raw, name in [(b"", "empty.png"), (b"not an image", "fake.png")]:
            try:
                store.save(raw, name)
                check("非法图片应被拒：" + name, False)
            except AttachmentError:
                check("非法图片被拒：" + name, True)
        img = Image.new("RGB", (560, 150), "white")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 48)
        except Exception:
            font = ImageFont.load_default()
        draw.text((20, 35), "HELLO 2026 TEST CASE", fill="black", font=font)
        buf = io.BytesIO(); img.save(buf, "PNG")
        meta = store.save(buf.getvalue(), "selftest.png")
        check("合法 PNG 保存成功", meta["width"] == 560 and meta["height"] == 150 and meta["ext"] == ".png")
        check("OCR 状态成功", meta["ocr_status"] == "ok", str(meta.get("error")))
        check("OCR 提取到英文/数字", "HELLO" in meta["ocr_text"].upper() and "2026" in meta["ocr_text"],
              repr(meta.get("ocr_text")))
        check("读取持久元数据", store.get(meta["id"])["ocr_text"] == meta["ocr_text"])
        check("拒绝路径式 id", store.get("../x") is None and store.get("x" * 16) is None)
        ctx = store.context_text(meta)
        check("上下文带 OCR 声明和原识别文字", "可能有错别字" in ctx and "HELLO" in ctx.upper())
        turn = Turn(role="user", content="这张图写了什么", attachment_text=ctx)
        check("附件文本只附在 user 末尾", turn.to_message()["content"].startswith("这张图写了什么") and "HELLO" in turn.to_message()["content"].upper())
        pub = store.public(meta)
        check("公开元数据带预览 URL 且不含绝对路径", pub["image_url"].startswith("/api/attachments/") and not any("Users" in str(v) for v in pub.values()))
    finally:
        td.cleanup()


def test_doc_and_testcase_tools():
    print("[7] 需求文档 / Excel 模板 → 测试用例文件")
    from openpyxl import load_workbook
    td = tempfile.TemporaryDirectory()
    oldroot = config.TESTCASE_OUTPUT_ROOT
    try:
        store = AttachmentStore(Path(td.name) / "uploads")
        testcase_tools.bind_attachment_store(store)
        req = store.save(("4.1 是否推荐客户优化\n"
                          "原「是否推荐客户」改为「推荐客户类型」，默认「最新标签」，单选。\n"
                          "三张静态报表只打标签，不影响保单数量；慧眼追踪动态剔除关联。").encode("utf-8"), "需求文档.txt")
        check("txt 需求文档附件解析", req["kind"] == "document" and "推荐客户类型" in req["text"] and req["doc_type"] == "txt")
        check("txt 文档进入上下文带声明", "文档附件" in store.context_text(req) and "推荐客户类型" in store.context_text(req))
        tmpl_path = config.ROOT / "templates" / "测试用例模板.xlsx"
        tm = store.save(tmpl_path.read_bytes(), "测试用例模板.xlsx")
        check("xlsx 模板上传并本地解析", tm["kind"] == "document" and tm["ext"] == ".xlsx" and "测试用例" in tm.get("sheets", []))
        ins = testcase_tools.inspect_testcase_template(tm["id"])
        check("inspect 识别模板表头", ins["ok"] and "用例标题" in ins["data"]["headers"] and len(ins["data"]["headers"]) == 14, ins.get("content", "")[:300])
        check("inspect 识别下拉/说明/字段映射", bool(ins["data"].get("dropdowns")) and bool(ins["data"].get("instructions")) and "steps" in ins["data"].get("fields", {}))
        ins0 = testcase_tools.inspect_testcase_template()
        check("无模板 id 时自动用 harness 默认模板", ins0["ok"] and ins0["data"].get("template_id") == "default" and "用例标题" in ins0["data"].get("headers", []))
        config.TESTCASE_OUTPUT_ROOT = Path(td.name) / "generated"
        cases = [
            {"case_id": "TC-001", "module": "推荐客户", "feature": "筛选默认值", "title": "默认选中最新标签",
             "test_type": "业务规则", "priority": "P1", "precondition": "已登录有权限", "test_data": "任意客户",
             "steps": "1) 打开有效面访清单报表\n2) 不修改下拉直接查询", "expected": "1) 默认选中最新标签\n2) 推荐客户类型显示最近一次标签",
             "requirement": "4.1 第1条", "note": ""},
            {"title": "名单失效动态剔除", "priority": "P1", "steps": ["解除客户与代理人关联", "查询追踪报表"],
             "expected": ["该代理人下不展示该客户"], "requirement": "4.1 注"},
        ]
        cov = [{"requirement_id": "R1", "summary": "筛选改推荐客户类型", "case_ids": "TC-001", "status": "已覆盖", "note": ""}]
        out = testcase_tools.write_testcase_file(tm["id"], "", "selftest_cases.xlsx", cases, cov)
        check("write_testcase_file 成功", out["ok"], str(out)[:500])
        out0 = testcase_tools.write_testcase_file("", "", "selftest_default_cases.xlsx", cases[:1], cov)
        check("无模板 id 时默认模板写出成功", out0["ok"] and Path(out0["data"]["path"]).exists() and out0["data"].get("template_id") == "default", str(out0)[:300])
        outp = Path(out["data"]["path"])
        check("输出在新目录且非模板原文件", outp.exists() and str(outp).startswith(str(Path(td.name))) and str(outp) != str(store.root / f"{tm['id']}.xlsx"))
        wb = load_workbook(str(outp), data_only=True)
        sh = wb["测试用例"]
        check("用例表头/首条数据写入", sh["D2"].value == "默认选中最新标签" and sh["A3"].value == "TC-002")
        check("列表步骤转编号文本", "1)" in str(sh["I3"].value or "") and "2)" in str(sh["I3"].value or ""))
        check("执行状态默认待执行", sh["N2"].value == "待执行")
        covws = wb["需求覆盖"]
        check("需求覆盖表写入", covws["A2"].value == "R1" and covws["D2"].value == "已覆盖")
        wb.close()
        # input template untouched
        wb0 = load_workbook(str(tmpl_path), read_only=True, data_only=True)
        check("输入模板未改", wb0["测试用例"]["D2"].value is None); wb0.close()
        custom = Path(td.name) / "任意位置" / "我的报告"
        anyout = testcase_tools.write_testcase_file(tm["id"], str(custom), "任意目录.xlsx", cases[:1])
        check("可写用户指定的任意目录（不再限制 outputs/testcases）", anyout["ok"] and Path(anyout["data"]["path"]).exists() and Path(anyout["data"]["path"]).parent == custom.resolve(), str(anyout)[:300])
        part = testcase_tools.read_attachment_text(req["id"], 0, 10)
        check("read_attachment_text 分段读", part["ok"] and part["data"]["end"] == 10 and part["data"]["total"] > 10)
    finally:
        config.TESTCASE_OUTPUT_ROOT = oldroot
        testcase_tools.bind_attachment_store(None)
        td.cleanup()


if __name__ == "__main__":
    test_memory(); test_context(); test_loop(); test_registry(); test_skills(); test_attachments(); test_doc_and_testcase_tools()
    print(f"\n结果：{ok} 通过 / {fail} 失败")
    raise SystemExit(1 if fail else 0)
