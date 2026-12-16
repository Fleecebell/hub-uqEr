"""
工具注册表：一处定义 schema，多处（Function Call / CLI）共用。

为什么集中在一处：
  不同接入方式如果各写一份工具定义，就会出现「FC 里叫 calculate、
  CLI 里叫 calc、别处又叫 math」这种漂移，对比时完全对不上。
  工具名、参数名、返回结构在这里定一次，之后各种包装只是「怎么把它们暴露出去」。

工具描述（description）不是写给老师看的，是写给模型看的：
模型完全靠它决定调哪个工具。描述写得含糊，选错工具就是必然结果。
"""

from . import calc, units

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "calculate": calc.calculate,        #calc.calculate：函数本身；calc.calculate(...) 才是调用它
    "percentage": calc.percentage,
    "convert_unit": units.convert_unit,
}

# ---------------------------------------------------------------- Schema 定义
#这是 **OpenAI function calling 规定的格式：
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算一个数学表达式。支持 + - * / // % ** 与括号，"
                           "以及 sqrt/abs/round/floor/ceil/min/max。"
                           "只要问题里出现需要算的数字，就必须用这个工具，不要心算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如 (12.5+7.5)*3 或 sqrt(2)。"
                                       "乘号写 *、除号写 /，不要用 × ÷。",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "percentage",
            "description": "求占比：part 占 whole 的百分之几。"
                           "用于「A 占 B 的比例」「完成率」「折扣力度」这类问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "part": {"type": "number", "description": "分子（部分量）"},
                    "whole": {"type": "number", "description": "分母（总量），不能为 0"},
                },
                "required": ["part", "whole"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_unit",
            "description": "单位换算。支持长度（mm/cm/m/km/in/ft/yd/mi）、"
                           "质量（mg/g/kg/t/oz/lb）、温度（c/f/k），也认中文单位名。"
                           "只能在同一类单位之间换算，换算完可以再用 calculate 继续算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "要换算的数值"},
                    "from_unit": {"type": "string", "description": "原单位，如 km、kg、c"},
                    "to_unit": {"type": "string", "description": "目标单位，如 mi、lb、f"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]  #工具列表


def get_specs(names: list[str] | None = None) -> list[dict]:  #调用时没有传参（modes/function_call/runner.py）
    """取工具的 schema。传 names 可以只暴露一部分（用来演示「去掉一个工具它会怎么坏」）。"""
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def get_python_schema() -> list[dict]:  #没有调用：留作「同一份定义、两种视图」的示例
    """
    CLI 模式用：只要参数名和是否必填，不需要 OpenAI 那一层 type/function 包装。
    这个「同一份定义、两种视图」正是多种接入方式能共存的根基。
    """
    out = []
    for s in TOOL_SPECS:
        fn = s["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": fn["parameters"]["properties"],
            "required": fn["parameters"].get("required", []),
        })
    return out


def dispatch(name: str, args: dict) -> dict:   #这里传参分别是模型读到的工具名和传参
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次参数错就把整条 Agent 循环打断，模型没机会「看到失败并纠正」。

    计算器版说明：原项目在这里还有一层 `mock_store`（离线回放 + 失败注入），
    本版工具是纯本地计算、结果确定，所以那一层删掉了，其余逻辑一字未变。
    """
    impl = TOOL_IMPLS.get(name)    #拿到工具对应的函数本身
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具。可用工具：{', '.join(TOOL_NAMES)}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    try:
        return impl(**args)   #**解包调用**。`args = {"value": 3.5, "from_unit": "km", "to_unit": "mi"}` 时，等价于 `convert_unit(value=3.5, from_unit="km", to_unit="mi")`
    except TypeError as e:    #参数名/数量不对
        return {"ok": False, "content": f"参数不匹配：{e}。请按工具 schema 里的参数名重试。",
                "error_type": "exec_error", "latency_ms": 0, "data": None}  
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}



"""
TOOL_SPECS                      列表：可以有多个工具
 └─ {}                         一个工具
     ├─ "type": "function"     固定值
     └─ "function": {}         工具本体
         ├─ "name"             工具名（模型调用时用它）
         ├─ "description"      什么时候用、不要什么时候用
         └─ "parameters"       JSON Schema
             ├─ "type": "object"
             ├─ "properties"   每个参数：类型 + 说明
             └─ "required"     哪些必填
"""
