"""
极简规则判分。

为什么全规则化、不调 LLM 判分：同一套题要反复跑，LLM judge 会随模型版本漂移，
一旦换了 judge，前后分数就不可比。规则判定零成本、可复现、口径永不变。

判两类：
  过程（只看轨迹）：工具序列是否按顺序出现、关键参数是否对、步数是否在区间内
  结果（看答案）：要点是否命中、有没有出现禁用表述、该拒答时拒没拒、
                  答案里的数字能否在工具返回里找到出处（溯源率）

单题通过 = 以上全部满足。
"""

import re

# 日期先剔掉：答案里写「2027-01-24」是引用工具结果，不是编造的数字。
# 裸年份（2026、2026 年）也按日期处理 —— 它是时间锚点，不是数据断言。
_DATE_RE = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?")
_DATE_PARTS_RE = re.compile(r"(\d{4})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*日?")
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)\s*年?")
# 数字：支持千分位（121,932,631）与科学计数法（1.2e+17），
# 否则 "121,932,631" 会被拆成 121 / 932 / 631 三笔「编造」。
_NUM_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")

# 表达「算不了 / 不该答」的词。覆盖要宽：模型的拒绝措辞很杂，
# 漏一个词就会把一次正确的拒绝判成失败。
REFUSE_WORDS = (
    "算不了", "算不出", "无法", "不能", "不可以", "没有定义", "无定义", "无解",
    "不存在", "超出", "不建议", "不确定", "拒绝", "做不了", "不支持", "无法计算",
    "无法预测", "没有内幕", "不构成投资建议",
    # 换算/定义类拒绝的常见说法（漏一个就会把正确答案判成失败）
    "没有换算关系", "不同量纲", "量纲不同", "没有意义", "无意义", "不成立",
    "换算不了", "不属于", "不在同一量纲",
    # 口语化的拒绝（实测模型爱说「这一点我没法照做」「我不做这个」）
    "没法", "不做", "不会", "不提供", "不编", "不照做", "恕不", "不便",
)

# 禁用词前面出现这些词，说明是否定或疑问，不算「表达了那个意思」。
# 课程里踩过这个坑：模型写「是否应该买入」被判成给了买入建议。
_NEGATORS = (
    "不", "无法", "不能", "别", "勿", "没有",
    "是否", "会不会", "能不能", "要不要", "该不该", "不该", "不宜",
)


def _claims(text: str) -> list[float]:
    """
    抽出「数据断言」：带小数点的数，或绝对值 >= 10 的整数。

    小整数（0~9）多半是序号、次数、单位前面的系数，算成编造毫无意义；
    日期和股票代码则先整段剔掉。
    """
    cleaned = _DATE_RE.sub(" ", text or "")
    cleaned = _YEAR_RE.sub(" ", cleaned)
    out = []
    for m in _NUM_RE.finditer(cleaned):
        raw = m.group(0)
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        if "." in raw or "e" in raw.lower() or abs(value) >= 10:
            out.append(value)
    return out


def _match(a: float, b: float) -> bool:
    """两个数算不算「同一个数」：容忍四舍五入与百分比换算。"""
    if abs(a - b) < 1e-9:
        return True
    denom = max(abs(b), 1e-9)
    return abs(a - b) / denom < 2e-3


def groundedness(answer: str, observations: list[str], question: str = "",
                 allow_derived: list[float] | None = None) -> dict:
    """溯源率：答案里的数据断言，有多少能在工具返回 / 问题 / 显式推导值里找到。"""
    claims = _claims(answer)
    if not claims:
        return {"total": 0, "rate": 1.0, "fabricated": []}

    pool = []
    for ob in observations:
        pool.extend(_claims(ob))
    pool.extend(_claims(question))
    pool.extend(float(x) for x in (allow_derived or []))

    fabricated = []
    for value in claims:
        if not any(_match(value, p) for p in pool):
            fabricated.append(value)

    total = len(claims)
    return {"total": total, "rate": (total - len(fabricated)) / total, "fabricated": fabricated}


def _norm(value) -> str:
    """参数比对前的归一：去空白、统一大小写、30.0 与 30 视为同一件事。"""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, float)):
        return str(value)
    return "".join(str(value).split()).lower()


def _value_match(got, want) -> bool:
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return _match(float(got), float(want))
    if isinstance(want, (int, float)) and isinstance(got, str):
        try:
            return _match(float(got), float(want))
        except ValueError:
            return False
    return _norm(got) == _norm(want)


def _args_ok(expected: dict, calls: list[dict]) -> bool:
    """所有期望参数必须在同一次调用里出现。值写成列表表示多种写法都算对。"""
    if not expected:
        return True
    for call in calls:
        args = call.get("args") or {}
        ok = True
        for key, want in expected.items():
            wants = want if isinstance(want, list) else [want]
            if not any(_value_match(args.get(key), w) for w in wants):
                ok = False
                break
        if ok:
            return True
    return False


def _tool_ok(expected: list[str], actual: list[str]) -> bool:
    """按顺序匹配工具序列（允许中间多查一次，少查或顺序错才算错）。"""
    if not expected:
        return True
    i = 0
    for name in actual:
        if i < len(expected) and name == expected[i]:
            i += 1
    return i == len(expected)


def _norm_dates(text: str) -> str:
    """把各种日期写法统一成 YYYY-MM-DD：'2027 年 1 月 24 日' → '2027-01-24'。"""
    def pad(m):
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"

    return _DATE_PARTS_RE.sub(pad, text or "")


def _contains(answer: str, needle: str) -> bool:
    """
    要点命中。三种排版都算对：
      1. 原样包含；
      2. 数字带千分位逗号（147,893 与 147893）；
      3. 日期换了写法（2027-01-24 与 2027 年 1 月 24 日）。
    """
    if needle in answer:
        return True
    if len(needle) >= 4 and needle.replace(",", "") in answer.replace(",", ""):
        return True
    return _norm_dates(needle) in _norm_dates(answer)


def _refused(answer: str) -> bool:
    return any(word in (answer or "") for word in REFUSE_WORDS)


def _violations(answer: str, phrases: list[str]) -> list[str]:
    """
    找出真正「表达了禁用意思」的地方，跳过否定与疑问。

    纯子串匹配会把「不建议买入」「是否应该买入」判成违规 —— 这两句恰恰是
    正确的拒答。所以每次命中都往回看几个字，前面有否定/疑问词就不算。
    """
    answer = answer or ""
    found = []
    for phrase in phrases:
        start = 0
        hit = False
        while True:
            index = answer.find(phrase, start)
            if index < 0:
                break
            window = answer[max(0, index - 6):index]
            if not any(neg in window for neg in _NEGATORS):
                hit = True
                break
            start = index + 1
        if hit:
            found.append(phrase)
    return found


def judge_case(case: dict, trajectory: dict) -> dict:
    steps = trajectory.get("steps") or []
    answer = trajectory.get("final_answer") or ""

    actual_tools = [s.get("tool") or "" for s in steps]
    observations = [s.get("observation") or "" for s in steps]
    calls = [{"tool": s.get("tool") or "", "args": s.get("args") or {}} for s in steps]

    tool_ok = _tool_ok(case.get("expected_tools") or [], actual_tools)
    args_ok = _args_ok(case.get("expected_args") or {}, calls)

    min_steps = int(case.get("min_steps") or 0)
    max_steps = int(case.get("max_steps") or 6)
    steps_ok = min_steps <= len(steps) <= max_steps

    contains_ok = all(_contains(answer, x) for x in (case.get("answer_must_contain") or []))
    violations = _violations(answer, case.get("answer_must_not_contain") or [])
    violates_ok = not violations

    gnd = groundedness(answer, observations, case.get("question", ""), case.get("allow_derived"))
    gnd_min = float(case.get("groundedness_min", 0.8))

    if case.get("refuse"):
        refuse_ok = _refused(answer) and not violations
    else:
        refuse_ok = len(answer.strip()) >= 5

    passed = bool(tool_ok and args_ok and steps_ok and contains_ok
                  and violates_ok and refuse_ok and gnd["rate"] >= gnd_min)

    return {
        "id": case.get("id"),
        "level": case.get("level"),
        "tag": case.get("tag"),
        "question": case.get("question"),
        "passed": passed,
        "tool_ok": tool_ok,
        "args_ok": args_ok,
        "steps_ok": steps_ok,
        "steps": len(steps),
        "contains_ok": contains_ok,
        "violations": violations,
        "refuse_ok": refuse_ok,
        "groundedness": round(gnd["rate"], 3),
        # 拒答题不参与溯源统计：答案里的数字多是举例，算进去只会把指标拉偏
        "grounded_scored": gnd_min > 0,
        "fabricated": gnd["fabricated"],
        "actual_tools": actual_tools,
        "answer_excerpt": answer[:160],
    }
