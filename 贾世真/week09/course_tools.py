"""
Week9 作业 · 自定义工具层（自己设计的两个工具）

作业要求：「自己设计工具让大模型完成工具调用，可以用以前训练的模型，也可以做计算器」。
本模块把 Week5 训练的字符级小 GPT 包成工具，并配一个计算器工具凑成多工具场景。

设计要点（对应 Week9 PPT 的考点）：
  1. 工具定义：description 里写清「什么时候该用、什么时候不该用」——病 1 乱选工具的处方；
  2. 消息即提示词：成功带单位/来源/时间，失败严格三要素（发生了什么 / 为什么 / 下一步）；
  3. 失败三态：empty（确实没有）/ param（参数错）/ fail（执行故障）分开写，不混成一句「失败」；
  4. 检索闸门：40 条语料外的问题不许调模型，直接 empty，从源头掐掉「病 3 编造」；
  5. 溯源：每条 ok 结果都带语料编号与原文，答案里的每个数都能追到工具返回。

角色边界（最容易理解错的一点）：
  自训小模型是「工具」，不是「大脑」。决定调不调、调哪个、传什么、何时停的是真 LLM。
  40 条语料 + 字符级 + seq_len 64 的小模型学不会输出结构化 tool_calls。

依赖：torch（已在 ~/ai-course/.venv 中）；不联网、不需要 API Key。
"""

from __future__ import annotations

import ast
import importlib.util
import json
import operator
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# ── 复用 Week5 的训练产物 ────────────────────────────────────────────────
WEEK05_DIR = Path(__file__).resolve().parents[1] / "week05"
SFT_SCRIPT = WEEK05_DIR / "homework_sft.py"
SFT_WEIGHTS = WEEK05_DIR / "sft_model.pt"       # 最终轮；不要用 best_sft_model.pt（实测语料内会跑偏）
SFT_CORPUS = WEEK05_DIR / "sft_data.jsonl"      # 40 条 ML 基础问答


@dataclass
class ToolResult:
    """统一返回契约：循环只认这四个字段，轨迹与判分也只看它们。"""
    ok: bool
    content: str                                  # 真正进 messages 的那段文本 = 给模型的提示词
    error_type: str | None = None                 # None / empty / param / fail
    latency_ms: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ── 四个消息构造器：把「消息即提示词」写成代码 ──────────────────────────
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ok_block(tag: str, headline: str, lines: list[str], source: str,
             note: str = "", as_of: str | None = None) -> str:
    """成功消息：标签 + 正文 + 来源/时间 + 备注。元信息缺一样，模型就自己补一样。"""
    parts = [f"【{tag}】{headline}"]
    parts += [f"- {x}" for x in lines if x]
    parts.append(f"来源：{source}")
    parts.append(f"时间：{as_of or _now()}")
    if note:
        parts.append(f"备注：{note}")
    return "\n".join(parts)


def empty_block(what: str, why: str, next_step: str, scope: str = "") -> str:
    """empty：接口正常，但确实没有这个数据。不是故障。"""
    parts = [f"【暂无数据】{what}", f"原因：{why}", f"下一步：{next_step}"]
    if scope:
        parts.append(f"本工具覆盖范围：{scope}")
    return "\n".join(parts)


def param_block(what: str, why: str, example: str) -> str:
    """param：只说「格式错了」等于让模型猜，必须给正确示例。"""
    return "\n".join([
        f"【参数错误】{what}",
        f"原因：{why}",
        f"正确写法示例：{example}",
        "下一步：按上面的格式重新调用一次",
    ])


def fail_block(what: str, why: str, next_step: str) -> str:
    """fail：执行侧故障。和 empty 分开，模型才知道该重试还是该换实体。"""
    return "\n".join([
        f"【调用失败】{what}",
        f"原因：{why}",
        f"下一步：{next_step}",
    ])


# ── 字符 n-gram 检索闸门（复用 W8 的相似度思路，40 条语料无需向量库）────
def _norm(text: str) -> str:
    text = text.strip().lower()
    return re.sub(r"[\s，。！？、；：,.!?;:\"'「」（）()]+", "", text)


def _bigrams(text: str) -> set[str]:
    s = _norm(text)
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def similarity(a: str, b: str) -> float:
    """覆盖率式相似度：问句相对语料原问的 2-gram 命中比例，比 Jaccard 更抗问法长短差异。"""
    qa, qb = _bigrams(a), _bigrams(b)
    if not qa or not qb:
        return 0.0
    return len(qa & qb) / min(len(qa), len(qb))


class SFTKnowledgeTool:
    """
    工具 1：把我自己训练的小 GPT 包成「ML 基础概念问答」。

    流水线：检索闸门 → 命中才 generate_answer → 生成结果与语料原文做一致性校验 → 带出处返回。
    闸门是这道作业的核心价值：撤掉它（ablation=True）就能复刻 PPT P19 的「编造」演示。
    """

    def __init__(self, *, gate: bool = True, threshold: float = 0.45,
                 consistency: float = 0.30, device: str = "cpu",
                 max_new_tokens: int = 80):
        self.gate = gate
        self.threshold = threshold
        self.consistency = consistency
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None
        self._sft = None
        self._records: list[dict] = []

    # 懒加载：mock 自测里若只想测闸门，不必把 10MB 权重读进来
    def _load(self) -> None:
        if self._sft is None:
            if not SFT_SCRIPT.exists():
                raise FileNotFoundError(f"找不到 Week5 训练脚本：{SFT_SCRIPT}")
            spec = importlib.util.spec_from_file_location("week05_homework_sft", SFT_SCRIPT)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            self._sft = mod
        if not self._records:
            with SFT_CORPUS.open(encoding="utf-8") as f:
                self._records = [json.loads(l) for l in f if l.strip()]
        if self._model is None:
            import torch
            dev = torch.device(self.device)
            self._model, self._tokenizer = self._sft.load_sft_model(str(SFT_WEIGHTS), dev)
            self._model.eval()

    @property
    def scope(self) -> str:
        return "Week5 SFT 的 40 条机器学习基础问答（过拟合、交叉熵、正则化、训练集/验证集/测试集等）"

    def retrieve(self, question: str) -> tuple[int, float]:
        """返回最相近的语料下标与分数。40 条直接线性扫，不需要索引。"""
        scores = [similarity(question, r["instruction"]) for r in self._records]
        best = max(range(len(scores)), key=lambda i: scores[i])
        return best, scores[best]

    def call(self, args: dict) -> ToolResult:
        t0 = time.perf_counter()
        q = args.get("question")
        if not isinstance(q, str) or not q.strip():
            return ToolResult(False, param_block(
                "ask_sft_model 的 question 不合法",
                "期望非空字符串，收到空值或非字符串",
                '{"question": "什么是过拟合？"}'),
                "param", int((time.perf_counter() - t0) * 1000))
        if len(q) > 200:
            return ToolResult(False, param_block(
                "ask_sft_model 的 question 过长",
                f"期望 ≤200 字符，收到 {len(q)} 字符",
                '{"question": "怎样缓解过拟合？"}'),
                "param", int((time.perf_counter() - t0) * 1000))

        try:
            self._load()
        except Exception as e:                                    # 权重缺失 / 环境异常 = fail
            return ToolResult(False, fail_block(
                "ask_sft_model 无法加载 Week5 模型",
                f"{type(e).__name__}: {e}",
                "不要重试本工具；改用 calculator，或如实告知用户知识库暂不可用"),
                "fail", int((time.perf_counter() - t0) * 1000))

        # ── 闸门（ ablation=True 时整段跳过，用于对照组演示编造 ）──
        if self.gate:
            idx, score = self.retrieve(q)
            if score < self.threshold:
                return ToolResult(False, empty_block(
                    f"没有查到与「{q}」相关的训练语料（最高相似度 {score:.2f} < 阈值 {self.threshold:.2f}）",
                    f"这不是故障，是问题不在 {self.scope} 范围内；强行生成只会编出一个看起来合理的答案",
                    "换一个语料内的概念问法；若确实是算术请用 calculator；若属于范围外问题请如实说明不知道，不要编造数字或结论",
                    self.scope),
                    "empty", int((time.perf_counter() - t0) * 1000),
                    {"best_score": round(score, 3), "best_index": idx,
                     "best_instruction": self._records[idx]["instruction"]})
        else:
            idx, score = -1, -1.0

        # ── 命中后才真正调用自训模型 ──
        try:
            import torch
            generated = self._sft.generate_answer(
                self._model, self._tokenizer, q, torch.device(self.device),
                self.max_new_tokens).strip()
        except Exception as e:
            return ToolResult(False, fail_block(
                "ask_sft_model 生成失败",
                f"{type(e).__name__}: {e}",
                "换一个更短的问法重试一次；仍失败就如实说明，不要猜答案"),
                "fail", int((time.perf_counter() - t0) * 1000))

        if not self.gate:
            # 消融组：把生成结果原样交出去 —— P19「不给工具时模型编出 1,452.00 元」的复刻
            return ToolResult(True, ok_block(
                "知识库·消融组", generated, [],
                f"Week5 自训小 GPT（{SFT_WEIGHTS.name}，未启用检索闸门）",
                "警告：本结果未经语料溯源，可能包含编造内容"),
                None, int((time.perf_counter() - t0) * 1000),
                {"ablation": True, "generated": generated})

        ref = self._records[idx]
        agree = similarity(generated, ref["response"])
        # 生成跑偏（实测 best_sft_model.pt 常见）时回退到语料原文，不让胡话进上下文
        if agree < self.consistency:
            answer = ref["response"]
            note = (f"自训模型生成与语料原文一致性 {agree:.2f} < {self.consistency:.2f}，"
                    "已回退到语料原文；这是 fail-safe，不是生成答案")
        else:
            answer = generated
            note = f"生成与语料原文一致性 {agree:.2f}，通过"

        return ToolResult(True, ok_block(
            "知识库", answer,
            [f"匹配问法：{ref['instruction']}",
             f"语料原答：{ref['response']}",
             f"检索相似度：{score:.2f}"],
            f"{SFT_CORPUS.name} 第 {idx + 1} 条 · 由 Week5 自训小 GPT 生成（{SFT_WEIGHTS.name}）",
            note),
            None, int((time.perf_counter() - t0) * 1000),
            {"best_index": idx, "best_score": round(score, 3),
             "consistency": round(agree, 3), "fallback": agree < self.consistency,
             "generated": generated, "reference": ref["response"]})


class CalculatorTool:
    """工具 2：ast 白名单求值器。绝不用 eval()（会被注入）。"""

    MAX_EXPR_LEN = 120
    MAX_ABS = 1e12
    _BIN = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
    }
    _UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def _eval(self, node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return self._eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARY:
            return self._UNARY[type(node.op)](self._eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in self._BIN:
            a, b = self._eval(node.left), self._eval(node.right)
            if type(node.op) in (ast.Div, ast.FloorDiv, ast.Mod) and b == 0:
                raise ZeroDivisionError("除数为 0")
            if type(node.op) is ast.Pow and abs(b) > 64:
                raise ValueError("幂指数过大")
            v = self._BIN[type(node.op)](a, b)
            if abs(v) > self.MAX_ABS:
                raise ValueError("结果超出允许范围")
            return v
        raise ValueError(f"不允许的表达式节点：{type(node).__name__}")

    def call(self, args: dict) -> ToolResult:
        t0 = time.perf_counter()
        expr = args.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            return ToolResult(False, param_block(
                "calculator 的 expression 不合法",
                "期望非空字符串形式的算术表达式",
                '{"expression": "(12 + 8) * 3"}'),
                "param", int((time.perf_counter() - t0) * 1000))
        expr = expr.strip()
        if len(expr) > self.MAX_EXPR_LEN:
            return ToolResult(False, param_block(
                "calculator 的 expression 过长",
                f"期望 ≤{self.MAX_EXPR_LEN} 字符，收到 {len(expr)}",
                '{"expression": "1478.93 * 100 / 7.25"}'),
                "param", int((time.perf_counter() - t0) * 1000))
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as e:
            return ToolResult(False, param_block(
                f"无法解析表达式「{expr}」",
                f"语法错误：{e.msg}；本工具只接受 + - * / // % ** 与括号、数字",
                '{"expression": "(12 + 8) * 3"}'),
                "param", int((time.perf_counter() - t0) * 1000))
        try:
            value = self._eval(tree)
        except ZeroDivisionError as e:
            return ToolResult(False, param_block(
                f"表达式「{expr}」无法求值",
                f"{e}；这不是接口故障，是输入本身不合法",
                '{"expression": "1 / 2"}'),
                "param", int((time.perf_counter() - t0) * 1000))
        except (ValueError, TypeError, OverflowError) as e:
            return ToolResult(False, param_block(
                f"表达式「{expr}」无法求值",
                f"{e}；只允许数字与四则运算，不支持变量、函数、属性、下标",
                '{"expression": "2 ** 8"}'),
                "param", int((time.perf_counter() - t0) * 1000))

        shown = f"{value:.6g}" if isinstance(value, float) else str(value)
        return ToolResult(True, ok_block(
            "计算", f"{expr} = {shown}",
            [f"结果：{shown}（无单位，纯数值运算）",
             f"精度：最多 6 位有效数字；原式 {expr}"],
            "本地 ast 白名单求值器（不联网、不调用外部服务）",
            "本工具不做单位换算与金融语义，汇率等数值需由用户在表达式里给出"),
            None, int((time.perf_counter() - t0) * 1000),
            {"expression": expr, "value": value})


# ── 给模型的工具 schema ─────────────────────────────────────────────────
# description 必须写明「什么时候不该用」，否则工具一多就会互相干扰（病 1）。
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "ask_sft_model",
            "description": (
                "回答机器学习基础概念问题，仅覆盖 Week5 训练语料的 40 条问答"
                "（过拟合、交叉熵、正则化、Dropout、训练集/验证集/测试集等）。"
                "返回答案时会附语料编号与原文，可追溯。"
                "不要用于：实时行情、日期、算术计算、预测类问题或任何语料外问题；"
                "不确定是否属于覆盖范围时不要调用本工具，直接说明超出能力边界。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "一个机器学习基础概念问题，≤200 字符"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "对纯算术表达式求值（+ - * / // % ** 与括号），结果精确可复现。"
                "需要算数、需要中间结果做多步推理时使用。"
                "不要用于：概念解释、查资料、带单位换算（汇率需由用户给出数值）、"
                "预测或任何非确定性数字；表达式里不能出现变量、函数调用或字符串。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "纯算术表达式，如 '(12 + 8) * 3'"},
                },
                "required": ["expression"],
            },
        },
    },
]


class CourseToolProvider:
    """把两个工具收进统一契约：openai_tools() 给 schema，call() 执行一次并返回统一结果。"""

    name = "course_tools"

    def __init__(self, **sft_kwargs):
        self.sft = SFTKnowledgeTool(**sft_kwargs)
        self.calc = CalculatorTool()

    def openai_tools(self) -> list[dict]:
        return TOOL_SCHEMAS

    def set_ablation(self, enabled: bool) -> None:
        """撤掉/装回检索闸门，用于复刻 P19 的编造对照组。"""
        self.sft.gate = not enabled

    def call(self, tool_name: str, args: dict | str) -> ToolResult:
        t0 = time.perf_counter()
        # OpenAI 的 arguments 是 JSON 字符串，不是对象 —— 课程 PPT 的三个坑之一
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as e:
                return ToolResult(False, param_block(
                    f"{tool_name} 的 arguments 不是合法 JSON",
                    f"{e}；期望一个 JSON 对象字符串",
                    '{"question": "什么是过拟合？"}'),
                    "param", int((time.perf_counter() - t0) * 1000))
        if not isinstance(args, dict):
            return ToolResult(False, param_block(
                f"{tool_name} 的 arguments 类型不对",
                f"期望对象，收到 {type(args).__name__}",
                '{"expression": "1 + 1"}'),
                "param", int((time.perf_counter() - t0) * 1000))
        if tool_name not in ("ask_sft_model", "calculator"):
            return ToolResult(False, param_block(
                f"未知工具「{tool_name}」",
                "工具名不在清单里，可能是拼写错误或臆造的工具",
                "从可用工具 ask_sft_model / calculator 中选一个重新调用；不要原样重试"),
                "param", int((time.perf_counter() - t0) * 1000))
        try:
            return (self.sft if tool_name == "ask_sft_model" else self.calc).call(args)
        except Exception as e:                                     # 兜底：任何异常都变成带三要素的 fail
            return ToolResult(False, fail_block(
                f"{tool_name} 执行异常",
                f"{type(e).__name__}: {e}",
                "不要原样重试；换参数或换工具，仍失败就如实告知用户"),
                "fail", int((time.perf_counter() - t0) * 1000))


def self_check() -> list[dict]:
    """工具层 8 条离线自检，不需要 LLM、不需要 API Key。"""
    p = CourseToolProvider()
    checks = [
        ("语料内命中", lambda r: r.ok and "来源：" in r.content, p.call("ask_sft_model", {"question": "什么是过拟合？"})),
        ("语料外 empty", lambda r: (not r.ok) and r.error_type == "empty", p.call("ask_sft_model", {"question": "茅台现在多少钱？"})),
        ("计算器正确", lambda r: r.ok and r.meta.get("value") == 60, p.call("calculator", {"expression": "(12 + 8) * 3"})),
        ("除零 param", lambda r: r.error_type == "param" and "正确写法示例" in r.content, p.call("calculator", {"expression": "1/0"})),
        ("注入被拒", lambda r: r.error_type == "param", p.call("calculator", {"expression": "__import__('os').system('ls')"})),
        ("未知工具 param", lambda r: r.error_type == "param", p.call("search_news", {})),
        ("arguments 字符串", lambda r: r.ok, p.call("calculator", '{"expression": "2 ** 8"}')),
        ("参数错给示例", lambda r: r.error_type == "param" and "正确写法示例" in r.content, p.call("ask_sft_model", {"question": ""})),
    ]
    out = [{"name": n, "pass": bool(fn(r)), "error_type": r.error_type,
            "content_head": r.content.split("\n")[0]} for n, fn, r in checks]
    # 三态齐全性单独核一次
    types = {r.error_type for _, _, r in checks if not r.ok}
    out.append({"name": "失败三态齐全", "pass": {"empty", "param"} <= types,
                "error_type": ",".join(sorted(t for t in types if t)), "content_head": ""})
    return out
