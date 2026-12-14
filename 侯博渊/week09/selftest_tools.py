"""
工具自检：不联网、不调模型，纯断言。

课程文档里留了一条「欠账」—— 工具本身的单元测试没单独建，边界行为只能靠
Agent 评测间接触发。这一层正好补上：直接证明每个工具对 3 类输入的反应。

跑法（在 code/ 目录下执行）：
  python week09/selftest_tools.py
退出码 0 = 全过；非 0 = 有用例失败。
"""

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from week09 import console, registry  # noqa: E402

# (说明, 工具, 参数, 期望 ok, 返回里必须出现的字符串)
CASES = [
    ("计算器：四则运算", "calc", {"expression": "(1478.93*100+38)/7.15"}, True, "20689"),
    ("计算器：浮点噪声", "calc", {"expression": "0.1+0.2"}, True, "= 0.3"),
    ("计算器：函数调用", "calc", {"expression": "sqrt(2)"}, True, "1.4142"),
    ("计算器：除零", "calc", {"expression": "1/0"}, False, "除数为 0"),
    ("计算器：语法错", "calc", {"expression": "1+"}, False, "正确写法示例"),
    ("计算器：注入代码", "calc", {"expression": "__import__('os').system('dir')"}, False, "参数错误"),
    ("计算器：指数过大", "calc", {"expression": "9**9**9"}, False, "指数"),
    ("计算器：空表达式", "calc", {"expression": "  "}, False, "表达式为空"),
    ("单位：米→英尺", "unit_convert", {"value": 1, "from_unit": "m", "to_unit": "ft"}, True, "3.2808"),
    ("单位：千克→磅", "unit_convert", {"value": 3, "from_unit": "kg", "to_unit": "lb"}, True, "6.6138"),
    ("单位：中文别名", "unit_convert", {"value": 1, "from_unit": "千克", "to_unit": "磅"}, True, "2.2046"),
    ("单位：温度", "unit_convert", {"value": 100, "from_unit": "C", "to_unit": "F"}, True, "212"),
    ("单位：跨量纲", "unit_convert", {"value": 1, "from_unit": "m", "to_unit": "kg"}, False, "没有换算关系"),
    ("单位：未知单位", "unit_convert", {"value": 1, "from_unit": "m", "to_unit": "光年"}, False, "单位表里没有"),
    ("日期：后推 30 天", "date_add", {"date": "2026-12-25", "days": 30}, True, "2027-01-24"),
    ("日期：前推 10 天", "date_add", {"date": "2027-01-01", "days": -10}, True, "2026-12-22"),
    ("日期：格式错", "date_add", {"date": "2026/12/25", "days": 1}, False, "YYYY-MM-DD"),
    ("日期：天数不是整数", "date_add", {"date": "2026-12-25", "days": 1.5}, False, "整数"),
    ("注册表：缺必填参数", "calc", {}, False, "参数错误"),
    ("注册表：工具不存在", "no_such_tool", {}, False, "没有名为"),
]


def main() -> int:
    console.ensure_utf8()
    print(f"{'结果':<4}{'用例':<22}{'error_type':<12}说明")
    failures = 0
    for name, tool, args, expect_ok, needle in CASES:
        result = registry.dispatch(tool, args)
        ok = bool(result.get("ok"))
        content = str(result.get("content") or "")
        good = (ok == expect_ok) and (needle in content)
        if not good:
            failures += 1
        print(f"{'OK  ' if good else 'FAIL':<4}{name:<22}{str(result.get('error_type')):<12}"
              f"{content.splitlines()[0][:80] if content else ''}")

    print()
    if failures:
        print(f"工具自检失败 {len(CASES) - failures}/{len(CASES)} 通过 —— 先修工具，再看 Agent 评测")
        return 1
    print(f"工具自检通过 {len(CASES)}/{len(CASES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
