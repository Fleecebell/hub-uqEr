"""
单位换算工具：长度 / 质量 / 温度。

设计要点和原项目的行情工具一样：
  - 先校验参数（单位认不认识、能不能互转），错就给出「正确写法示例」；
  - 成功消息必须带**单位**和**换算关系**，否则模型会自己编一个系数；
  - 同类别才可换算，跨类别（米 → 千克）要明确说「不可能」，而不是猜一个。
"""

import time

from . import messages

# 每个类别：单位 → 换算到基准单位的系数
_LENGTH = {  #长度：所有单位先换算到「米」，再除回去
    "mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
    "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344,
}
_MASS = {  #质量：所有单位先换算到「千克」
    "mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0,
    "oz": 0.028349523125, "lb": 0.45359237,
}
_TEMPERATURE = {"c", "f", "k"}

_CATEGORIES = {
    "length": _LENGTH,
    "mass": _MASS,
    "temperature": None,  # 特殊处理，不是乘法
}

_ALIAS = {
    "米": "m", "千米": "km", "公里": "km", "厘米": "cm", "毫米": "mm",
    "英尺": "ft", "英寸": "in", "码": "yd", "英里": "mi",
    "克": "g", "千克": "kg", "公斤": "kg", "吨": "t", "毫克": "mg",
    "磅": "lb", "盎司": "oz",
    "摄氏度": "c", "华氏度": "f", "开尔文": "k",
}

# 温度不是"乘一个系数"，每种组合各有一条公式，写进消息里让模型不必猜
_TEMP_FORMULA = {
    ("c", "f"): "华氏度 = 摄氏度 × 9/5 + 32",
    ("f", "c"): "摄氏度 = (华氏度 − 32) × 5/9",
    ("c", "k"): "开尔文 = 摄氏度 + 273.15",
    ("k", "c"): "摄氏度 = 开尔文 − 273.15",
    ("f", "k"): "开尔文 = (华氏度 − 32) × 5/9 + 273.15",
    ("k", "f"): "华氏度 = (开尔文 − 273.15) × 9/5 + 32",
}


def _normalize(unit: object) -> str:
    text = str(unit or "").strip().lower()
    return _ALIAS.get(text, text)


def _category_of(unit: str) -> str | None:  #判断这个单位属于哪一类；认不出来返回 None → 调用方报错
    if unit in _LENGTH:
        return "length"
    if unit in _MASS:
        return "mass"
    if unit in _TEMPERATURE:
        return "temperature"
    return None


def _convert_temperature(value: float, src: str, dst: str) -> float:  #温度不是乘系数：先统一转成摄氏度，再转目标单位
    # 先统一转成摄氏度
    if src == "c":
        celsius = value
    elif src == "f":
        celsius = (value - 32) * 5 / 9
    else:  # k
        celsius = value - 273.15

    if dst == "c":
        return celsius
    if dst == "f":
        return celsius * 9 / 5 + 32
    return celsius + 273.15


def convert_unit(value: object, from_unit: object, to_unit: object) -> dict:  #工具三：单位换算（长度/质量/温度）
    """把 value 从 from_unit 换算成 to_unit。"""
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    def _elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    try:
        amount = float(value)
    except (TypeError, ValueError):
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "convert_unit", "value", "数字", value, example="value=3.5",
            ),
        )
        result["latency_ms"] = _elapsed()
        return result

    src = _normalize(from_unit)  #先做别名归一：把「公里」「摄氏度」这类中文名转成 km / c
    dst = _normalize(to_unit)
    src_cat = _category_of(src)
    dst_cat = _category_of(dst)

    if src_cat is None or dst_cat is None:
        unknown = from_unit if src_cat is None else to_unit
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "convert_unit", "from_unit / to_unit",
                "支持的单位：长度 mm cm m km in ft yd mi；质量 mg g kg t oz lb；温度 c f k（也认中文名）",
                f"无法识别 {unknown!r}",
                example="value=3.5, from_unit=km, to_unit=mi",
            ),
        )
        result["latency_ms"] = _elapsed()
        return result

    if src_cat != dst_cat:  #跨类别直接拒绝：米 → 千克是不可能的事，猜一个系数比报错更糟
        result.update(
            error_type="exec_error",
            content=messages.fail_block(
                "单位换算",
                f"{src}（{src_cat}）和 {dst}（{dst_cat}）不是同一类单位，不能互相换算。",
                next_steps=[
                    "确认你要换的两个单位属于同一类（长度/质量/温度）",
                    "如果是要算「每公里耗油多少升」这类复合量，请用 calculate 组合计算",
                    "不要自己编一个换算系数",
                ],
            ),
        )
        result["latency_ms"] = _elapsed()
        return result

    if src_cat == "temperature":
        out = _convert_temperature(amount, src, dst)
        formula = _TEMP_FORMULA.get((src, dst), f"{amount} {src} → {out} {dst}")
    else:
        table = _CATEGORIES[src_cat]
        base = amount * table[src]
        out = base / table[dst]
        factor = table[src] / table[dst]
        formula = f"1 {src} = {messages.num(factor, 6)} {dst}"

    result.update(
        ok=True,
        data={"value": amount, "from": src, "to": dst, "result": out, "category": src_cat},
        content=messages.ok_block(
            "单位换算",
            f"{messages.num(amount)} {src} = {messages.num(out, 6)} {dst}",
            items=[f"换算关系 {formula}"],
            source="本地换算表（不联网）",
            as_of=messages.now_str(),
            note="换算结果保留到小数点后 6 位；回答时请写出原值与目标单位。",
        ),
    )
    result["latency_ms"] = _elapsed()
    return result


def supported_units() -> dict:
    """给 CLI 帮助与自检用。"""
    return {
        "length": sorted(_LENGTH),
        "mass": sorted(_MASS),
        "temperature": sorted(_TEMPERATURE),
    }
