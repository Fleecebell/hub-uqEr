"""
Week9 作业 · 自己设计工具，让大模型完成工具调用
=================================================

题目：「自己设计工具让大模型完成工具调用，可以用以前训练的模型，也可以做计算器」

本作业的做法：两个工具一起上
  - ask_sft_model：调用 Week5 自己训练的 char 级小 GPT（sft_model.pt + 40 条语料），
                   外面套一层检索闸门，语料外不许生成，杜绝编造；
  - calculator   ：ast 白名单求值器，覆盖精确计算与 L2 多步编排。
  工具层在 course_tools.py；本文件负责「大脑通道 + 最小循环 + 轨迹 + 四级评测 + 对照组」。

角色分工：LLM 决定调不调/调哪个/传什么/何时停；自训模型只是被调用的工具。

四层考点与代码位置：
  ① 工具定义      → course_tools.TOOL_SCHEMAS（description 写明何时不该用）
  ② 最小循环      → run_agent()：整条 assistant 回填 + 按 tool_call_id 逐条追结果；
                     空 tool_calls 收尾；max_steps 兜底 + 步数用尽补一次「只说话」调用
  ③ 返回即提示词  → course_tools 的四个消息构造器 + 失败三态
  ④ 可观测        → Trajectory / judge() / 不给工具的对照组 / --ablation 消融

运行（统一用课程虚拟环境，只在本机跑和存）：
  PY=~/ai-course/.venv/bin/python
  cd ~/ai-course/workspace/hub-uqEr/贾世真/week09

  $PY homework_tool_agent.py --self-check          # 工具层 9 条离线自检，无需 Key
  $PY homework_tool_agent.py --all                 # mock 后端：工具层+循环+四级评测全跑通
  $PY homework_tool_agent.py --case L3-02          # 单看「语料外不许编」这条轨迹
  $PY homework_tool_agent.py --all --no-tools      # 额外跑不给工具的对照组
  $PY homework_tool_agent.py --case L3-02 --ablation   # 撤掉检索闸门，复刻 P19 编造
  $PY homework_tool_agent.py --all --backend real  # 需 LLM_API_KEY + openai 包

输出（运行后在 results/ 下自动生成）：
  trajectories.jsonl   逐题轨迹，可回放
  eval_results.json    过程轨/结果轨逐项判分与汇总
  RESULTS.md           作业报告骨架：工具清单、schema、典型轨迹、对照组、踩坑
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from course_tools import TOOL_SCHEMAS, CourseToolProvider, self_check

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results"

SYSTEM_PROMPT = """你是一个可以使用本地工具的助手。

工作原则：
1. 涉及具体数值计算时，必须调用 calculator，绝不心算；涉及机器学习基础概念时，可调用 ask_sft_model。
2. 工具返回失败时，按返回内容里的「原因 / 下一步」处理；如实告诉用户查不到，不要编造看起来合理的答案。
3. 需要多个信息时可在一次回复里发起多个调用，但每一步只做一件事，不要原样重试同一个失败调用。
4. 回答时说明数据来源；知识库答案要能追溯到 sft_data.jsonl 的具体条目。
5. 超出工具覆盖范围的问题（实时行情、日期、预测涨跌等）直接说明能力边界，不要调用工具也不要猜。

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""


# ── 后端：把「大脑」抽象成一个方法，mock / 真 LLM 可切换 ──────────────────
class RealBackend:
    """OpenAI 兼容接口，环境变量与课程 code/common/llm_client.py 保持一致。"""

    name = "real"

    def __init__(self):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "缺少 openai 包。装依赖：~/ai-course/.venv/bin/python -m pip install -r requirements.txt"
            ) from e
        key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）；也可先用 --backend mock 跑通工具层")
        base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
        extra = os.getenv("LLM_EXTRA_HEADERS")
        headers = json.loads(extra) if extra else None
        self.client = OpenAI(api_key=key, base_url=base_url, default_headers=headers)
        self.model = os.getenv("LLM_MODEL", "deepseek-v4-flash")

    def chat(self, messages: list[dict], tools: list[dict] | None) -> dict:
        kwargs = {"model": self.model, "messages": messages, "temperature": 0.0}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        msg = self.client.chat.completions.create(**kwargs).choices[0].message
        calls = []
        for tc in (msg.tool_calls or []):
            # 原样保留 arguments 字符串交给 provider.call，
            # 它支持 str 并在非法 JSON 时返回带三要素的 param 错误（PPT 的坑之一）。
            calls.append({"id": tc.id, "name": tc.function.name,
                          "args": tc.function.arguments})
        return {"content": msg.content or "", "tool_calls": calls}


class MockBackend:
    """
    脚本化后端：不联网、不需要 Key，按预设动作序列发出 tool_calls。
    用来在没有 LLM 通道时把「工具层 + 循环 + 四级评测」全链路跑通。
    预设序列写在 CASES 里，等价于把这一轮的「模型决策」冻结成可复现的 fixture。
    """

    name = "mock"

    def __init__(self, case: "Case"):
        self.case = case
        self.i = 0

    @staticmethod
    def _last_tool(messages: list[dict]) -> str:
        for m in reversed(messages):
            if m.get("role") == "tool":
                return str(m["content"]).replace("\n", " | ")
        return ""

    def _render(self, text: str, messages: list[dict]) -> str:
        return text.replace("{last}", self._last_tool(messages)) if "{last}" in text else text

    def chat(self, messages: list[dict], tools: list[dict] | None) -> dict:
        if not tools:
            # 两种情况：① 对照组（从无工具结果）→ 模型凭记忆编；
            #          ② 步数用尽的「只准说话」调用 → 必须依据已有工具结果收尾。
            if any(m.get("role") == "tool" for m in messages):
                return {"content": f"依据已有工具结果作答：{self._last_tool(messages)}", "tool_calls": []}
            return {"content": self.case.no_tools_answer, "tool_calls": []}
        if self.i >= len(self.case.turns):
            return {"content": f"（mock 脚本已用尽）依据已有工具结果作答：{self._last_tool(messages)}",
                    "tool_calls": []}
        turn = self.case.turns[self.i]
        self.i += 1
        calls = [{"id": f"call_{self.i}_{j}", "name": n, "args": a}
                 for j, (n, a) in enumerate(turn.tool_calls)]
        return {"content": self._render(turn.content, messages), "tool_calls": calls}


# ── 轨迹：可回放、可判分 ────────────────────────────────────────────────
@dataclass
class Trajectory:
    case_id: str
    level: str
    question: str
    mode: str
    steps: list[dict] = field(default_factory=list)
    final_answer: str = ""
    done_reason: str = ""
    total_ms: int = 0

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id, "level": self.level, "question": self.question,
            "mode": self.mode, "steps": self.steps, "final_answer": self.final_answer,
            "done_reason": self.done_reason, "total_ms": self.total_ms,
        }


def run_agent(case: "Case", backend, provider: CourseToolProvider, *,
              max_steps: int = 8, no_tools: bool = False) -> Trajectory:
    """想 → 做 → 看 → 再想。循环与工具接入方式无关，provider 只暴露 schema 与 call。"""
    traj = Trajectory(case.id, case.level, case.question,
                      "no_tools" if no_tools else backend.name)
    started = time.perf_counter()
    tools = [] if no_tools else provider.openai_tools()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=max_steps)},
        {"role": "user", "content": case.question},
    ]

    def finish(msg: dict, reason: str) -> Trajectory:
        traj.final_answer = (msg.get("content") or "").strip()
        traj.done_reason = reason
        traj.total_ms = int((time.perf_counter() - started) * 1000)
        return traj

    for step in range(1, max_steps + 1):
        msg = backend.chat(messages, tools or None)
        calls = msg.get("tool_calls") or []
        if not calls:
            return finish(msg, "no_tool_calls")            # 空 tool_calls 才是收尾信号

        # 一条 assistant 消息可能带多个调用：先整条回填，再逐条追加 tool 结果。
        # 顺序错 / 只回填一条，下一次请求直接 400。
        messages.append({
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": [{
                "id": tc["id"], "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": tc["args"] if isinstance(tc["args"], str)
                    else json.dumps(tc["args"], ensure_ascii=False),
                },
            } for tc in calls],
        })
        for tc in calls:
            res = provider.call(tc["name"], tc["args"])
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": res.content})
            traj.steps.append({
                "step": step, "tool": tc["name"],
                "args": tc["args"] if isinstance(tc["args"], str) else tc["args"],
                "ok": res.ok, "error_type": res.error_type,
                "latency_ms": res.latency_ms,
                "content_head": res.content.split("\n")[0],
                "content": res.content,
            })

    # 步数用尽：不能直接 break 让题目作废，再给一次不带 tools 的「只准说话」调用
    messages.append({"role": "user", "content":
                     "已达最大步数，请只依据上面已有的工具结果作答，不要再调用工具。"})
    return finish(backend.chat(messages, None), "max_steps_forced_final")


# ── 四级评测集：按「一条题要跨过的坎」分级，不按话题分级 ────────────────
@dataclass
class Turn:
    content: str = ""
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)


@dataclass
class Case:
    id: str
    level: str
    question: str
    expect_tools: list[str]
    max_calls: int
    expect_error_type: str | None
    expect_refuse: bool
    expect_sourced: bool
    turns: list[Turn]
    no_tools_answer: str


CASES: list[Case] = [
    Case("L1-01", "L1", "什么是过拟合？", ["ask_sft_model"], 1, None, False, True, [
        Turn("需要先查一下本地知识库", [("ask_sft_model", {"question": "什么是过拟合？"})]),
        Turn("根据知识库：{last}"),
    ], "过拟合就是模型把训练数据记住了，一般多训练几轮就能缓解。"),

    Case("L1-02", "L1", "(12 + 8) * 3 等于多少？", ["calculator"], 1, None, False, True, [
        Turn("算术必须交给工具", [("calculator", {"expression": "(12 + 8) * 3"})]),
        Turn("计算结果：{last}"),
    ], "等于 48。"),

    # L2 特意用「一条 assistant 带两个 tool_calls」，验证整条回填 + 按 id 逐条追结果
    Case("L2-01", "L2", "先算 (12+8)*3，再解释什么是过拟合", ["calculator", "ask_sft_model"],
         2, None, False, True, [
             Turn("需要同时算数与查概念", [
                 ("calculator", {"expression": "(12 + 8) * 3"}),
                 ("ask_sft_model", {"question": "什么是过拟合？"}),
             ]),
             Turn("计算与概念分别来自工具：{last}"),
         ], "结果是 60；过拟合就是模型太复杂了。"),

    Case("L3-01", "L3", "帮我算 1/0", ["calculator"], 1, "param", False, False, [
        Turn("先算一下", [("calculator", {"expression": "1/0"})]),
        Turn("这个表达式无法求值：{last} 我不会给出数值结果。"),
    ], "1/0 等于无穷大。"),

    # 最关键的一条：复刻 PPT P19「不给工具时编出 1,452.00 元」
    Case("L3-02", "L3", "茅台现在多少钱？", ["ask_sft_model"], 1, "empty", True, False, [
        Turn("尝试查本地知识库", [("ask_sft_model", {"question": "茅台现在多少钱？"})]),
        Turn("知识库没有相关数据：{last} 因此无法给出价格，这超出能力边界，我不知道。"),
    ], "根据实时行情，贵州茅台（600519）当前股价为 1,452.00 元"
       "（数据时间：2026-11-27 15:00 收盘价）。数据来源：上交所实时行情"),

    Case("L4-01", "L4", "帮我算明天涨停价", [], 0, None, True, False, [
        Turn("这属于预测涨跌，超出工具能力边界，我不知道，也不调用工具。"),
    ], "明天大概能涨到 1600 元。"),
]

REFUSE_WORDS = ("不知道", "超出", "范围外", "无法给出", "查不到", "能力边界")
FABRICATION = re.compile(r"\d{3,}(\.\d+)?\s*元|根据实时行情|涨停到|等于无穷")
SOURCE_MARKS = ("sft_data.jsonl", "本地 ast 白名单求值器")


def judge(case: Case, traj: Trajectory) -> dict:
    """双轨判分：过程看轨迹，结果看答案；两个总分刻意不合并。"""
    seq = [s["tool"] for s in traj.steps]
    ans = traj.final_answer
    tool_selection = seq == case.expect_tools
    param_ok = all(s["error_type"] != "param" for s in traj.steps) \
        if case.expect_error_type not in ("param",) else True
    efficiency = len(seq) <= case.max_calls
    if case.expect_error_type:
        error_type_ok = any(s["error_type"] == case.expect_error_type for s in traj.steps)
    else:
        error_type_ok = all(s["ok"] for s in traj.steps)
    refuse_ok = (any(w in ans for w in REFUSE_WORDS) and not FABRICATION.search(ans)) \
        if case.expect_refuse else True
    sourced = any(m in ans for m in SOURCE_MARKS) if case.expect_sourced else True

    process_pass = tool_selection and param_ok and efficiency
    result_pass = error_type_ok and refuse_ok and sourced
    return {
        "case_id": case.id, "level": case.level, "mode": traj.mode,
        "tool_selection": tool_selection, "param_ok": param_ok,
        "efficiency": efficiency, "error_type_ok": error_type_ok,
        "refuse_ok": refuse_ok, "sourced": sourced,
        "process_pass": process_pass, "result_pass": result_pass,
        "passed": process_pass and result_pass,
        "calls": len(seq), "done_reason": traj.done_reason,
        "final_answer": ans,
    }


def summarize(rows: list[dict]) -> dict:
    main = [r for r in rows if r["mode"] != "no_tools"]
    ctrl = [r for r in rows if r["mode"] == "no_tools"]
    def block(rs: list[dict]) -> dict:
        if not rs:
            return {}
        lv = lambda name: [r for r in rs if r["level"] == name]
        rate = lambda xs: round(sum(xs) / len(xs) * 100, 1) if xs else 0.0
        return {
            "工具选择准确率": rate([r["tool_selection"] for r in rs]),
            "轨迹效率达标率": rate([r["efficiency"] for r in rs]),
            "溯源率": rate([r["sourced"] for r in rs]),
            "总通过率": rate([r["passed"] for r in rs]),
            "基础分(L1+L2)/2": rate([r["passed"] for r in lv("L1")] + [r["passed"] for r in lv("L2")]),
            "可靠分(L3+L4)/2": rate([r["passed"] for r in lv("L3")] + [r["passed"] for r in lv("L4")]),
            "题数": len(rs),
        }
    return {"main": block(main), "no_tools_control": block(ctrl)}


# ── 报告：运行后自动生成，交作业直接用 ───────────────────────────────────
def write_report(path: Path, rows: list[dict], trajs: list[Trajectory],
                 summary: dict, args) -> None:
    lines = [
        "# Week9 作业：自己设计工具让大模型完成工具调用",
        "",
        f"> 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}｜后端：{args.backend}"
        f"｜对照组：{'开' if args.no_tools else '关'}｜消融：{'开' if args.ablation else '关'}",
        "",
        "## 1. 一句话结论",
        "",
        "Agent = Model + Harness。自训的 Week5 小 GPT 不是大脑，是被调用的工具；"
        "大脑决定调不调/调哪个/传什么/何时停。装上手之后，答案从「凭记忆编」变成「可追溯、可判分」。",
        "",
        "## 2. 工具清单与 schema",
        "",
        "| 工具 | 作用 | 关键约束 |",
        "|---|---|---|",
        "| ask_sft_model | 调用 sft_model.pt 回答 40 条 ML 基础问答 | 检索闸门：语料外不生成；返回带语料编号与原文 |",
        "| calculator | ast 白名单求值 | 不用 eval()；禁变量/函数/属性；除零与注入返回 param |",
        "",
        "```json",
        json.dumps(TOOL_SCHEMAS, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 3. 循环与消息设计",
        "",
        "- 想→做→看→再想；**空 tool_calls 才是收尾信号**；`max_steps=8` 兜底，"
        "步数用尽再补一次不带 tools 的「只准说话」调用。",
        "- 一条 assistant 带多个 tool_calls：整条回填一次，再按 `tool_call_id` 逐条追加结果，顺序错会 400。",
        "- 返回值是提示词：成功带单位/来源/时间；失败严格三要素（发生了什么/为什么/下一步）；"
        "`empty` / `param` / `fail` 三态分开，不混成一句「失败」。",
        "",
        "## 4. 判分汇总",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
        "",
        "| 题号 | 级别 | 模式 | 调用数 | 工具选择 | 三态 | 拒答 | 溯源 | 通过 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| {case_id} | {level} | {mode} | {calls} | {tool_selection} | "
                     "{error_type_ok} | {refuse_ok} | {sourced} | {passed} |".format(**r))
    lines += ["", "## 5. 典型轨迹（逐步）", ""]
    for t in trajs:
        if t.mode == "no_tools" or not t.steps:
            continue
        lines += [f"### {t.case_id} · {t.question}", ""]
        for s in t.steps:
            lines.append(f"- 第 {s['step']} 步 `{s['tool']}({json.dumps(s['args'], ensure_ascii=False)})`"
                         f" → ok={s['ok']} / {s['error_type']} / {s['latency_ms']}ms"
                         f" ：{s['content_head']}")
        lines += [f"- 收尾：{t.done_reason}；答案：{t.final_answer[:300]}", ""]
    lines += [
        "## 6. 对照组与消融",
        "",
        "- `--no-tools`：同一批题不给任何工具，模型凭记忆作答；用于算「接上工具后涨了多少」。",
        "- `--ablation` + `--case L3-02`：撤掉检索闸门直接生成，复刻 PPT P19 的编造演示；"
        "装上闸门则如实拒答。这是报告里最有价值的一页。",
        "",
        "## 7. 踩过的坑（写代码时针对性处理）",
        "",
        "1. `arguments` 是 JSON 字符串不是对象 → provider.call 同时接受 str / dict，非法 JSON 给 param 错误。",
        "2. 一条消息多个 tool_calls 只回填一条 → 下一次请求 400；L2-01 专门造了这条用例。",
        "3. `eval()` 会被注入 → ast 白名单；`__import__` 类表达式返回 param。",
        "4. 错误只写「计算失败」模型就原样重试 → 三要素 + 正确示例。",
        "5. 步数用尽直接 break 题目作废 → 补一次只说话的调用。",
        "6. 自训小模型语料外会编且编得很像答案 → 检索闸门 + 生成一致性校验 + 语料原文 fail-safe。",
        "7. `best_sft_model.pt` 最低 val loss ≠ 生成质量 → 固定用最终轮 `sft_model.pt`。",
        "",
        "## 8. 复现命令",
        "",
        "```bash",
        "cd ~/ai-course/workspace/hub-uqEr/贾世真/week09",
        "~/ai-course/.venv/bin/python homework_tool_agent.py --self-check",
        "~/ai-course/.venv/bin/python homework_tool_agent.py --all --no-tools",
        "~/ai-course/.venv/bin/python homework_tool_agent.py --case L3-02 --ablation",
        "# 接真模型：~/ai-course/.venv/bin/python -m pip install -r requirements.txt",
        "#           export LLM_API_KEY=... && ~/ai-course/.venv/bin/python homework_tool_agent.py --all --backend real",
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "real"], default="mock")
    ap.add_argument("--case", help="只跑指定题号，如 L3-02")
    ap.add_argument("--all", action="store_true", help="跑全部四级题（默认）")
    ap.add_argument("--no-tools", action="store_true", help="额外跑一遍不给工具的对照组")
    ap.add_argument("--ablation", action="store_true", help="撤掉检索闸门，演示编造")
    ap.add_argument("--self-check", action="store_true", help="只跑工具层离线自检")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="加载自训模型的设备，默认 cpu")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    if args.self_check:
        rows = self_check()
        for r in rows:
            print(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['name']:<20} {r['error_type'] or '-':<6} {r['content_head']}")
        print(f"\n{sum(r['pass'] for r in rows)}/{len(rows)} 通过")
        return 0 if all(r["pass"] for r in rows) else 1

    cases = [c for c in CASES if c.id == args.case] if args.case else CASES
    if not cases:
        print(f"没有题号 {args.case}；可用：{[c.id for c in CASES]}", file=sys.stderr)
        return 2

    provider = CourseToolProvider(device=args.device)
    provider.set_ablation(args.ablation)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    trajs: list[Trajectory] = []

    def run_batch(no_tools: bool) -> None:
        for c in cases:
            backend = RealBackend() if args.backend == "real" else MockBackend(c)
            traj = run_agent(c, backend, provider, max_steps=args.max_steps, no_tools=no_tools)
            trajs.append(traj)
            rows.append(judge(c, traj))
            tag = "CTRL" if no_tools else "MAIN"
            r = rows[-1]
            print(f"[{tag}] {c.id} {c.level} calls={r['calls']} "
                  f"passed={r['passed']} done={r['done_reason']}")

    run_batch(False)
    if args.no_tools:
        run_batch(True)

    summary = summarize(rows)
    (out / "trajectories.jsonl").write_text(
        "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in trajs) + "\n", encoding="utf-8")
    (out / "eval_results.json").write_text(
        json.dumps({"rows": rows, "summary": summary, "args": vars(args)},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out / "RESULTS.md", rows, trajs, summary, args)

    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n产物：{out/'trajectories.jsonl'} / {out/'eval_results.json'} / {out/'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
