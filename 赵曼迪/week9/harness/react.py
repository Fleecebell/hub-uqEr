"""
ReAct 主循环（沿用原 week9 的结构，只换了系统提示词和默认步数）。

多种接入方式（本版是 Function Call / CLI）共用这一个循环，差别只在 ToolProvider：
  - 循环负责「问模型 → 解析动作 → 执行 → 回填观察 → 再问」；
  - Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。

这是本讲的结构性结论：**Agent 的循环逻辑与工具的接入方式无关**。
只要换 Provider，同一段循环代码就能驱动进程内函数、子进程命令、跨进程协议。
"""

import time
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = """你是一名计算助手，可以调用工具完成数学运算、占比与单位换算。

工作原则：
1. 任何涉及数字计算的问题，都必须调用工具，绝不心算或凭印象给结果。
2. 一次只做一件事：先换算再计算，就分成两步调用。
3. 工具失败时，如实说明「算不了」以及原因，不要编一个看起来合理的数字；
   可以根据工具给出的提示改写法后重试一次。
4. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
5. 回答时写出算式（如 `(12.5+7.5)*3 = 60`），并说明用了哪个工具、单位是什么。

当前最多允许 {max_steps} 步工具调用，请用最少步骤解决问题。"""


class ToolProvider(Protocol):   #Protocol：我不管你是什么类、继承自谁，只要你有这两个方法+name，你就能插进来
    """工具接入方的契约。多种模式各自实现，循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:   #同步 | "我能用哪些工具？长什么样？" | 循环开始**前**一次 
        """返回给模型的工具 schema（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:  # **异步** | "帮我执行这一次调用" | 每收到一个 `tool_call` 就调一次；只有async，没有await，这里是假异步
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms}。"""
        ...
    #`content` 就是**要喂回模型的那段话：tool/messages造的

Emit = Callable[[dict], None]  #Emit 这个类型 = 接收一个 dict、返回 None 的可调用对象


def _noop(_event: dict) -> None:
    pass    #一个具体实现


class NoToolProvider:
    """
    不给任何工具的对照实现（「纯靠模型自己」的基线）。

    它的作用不是演示，而是给曲线一个起点：
    「同一个模型、同一个问题，不接工具能拿多少分」。
    没有这个数，「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:  #`openai_tools()` 返回**空列表** → `chat()` 里 `if tools:` 为假 →请求里根本不带 `tools` 参数 → 模型**不知道有工具这回事**，只能凭记忆答
        return []

    async def call(self, tool_name: str, args: dict) -> dict:  #`call()` 永远不会被调到（因为模型拿不到工具清单），但还是给个实现，保证接口完整（万一以后有 bug 走到这里，也返回结构化失败而不是 `AttributeError`）
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error", "latency_ms": 0}
    #这个类的意义不在演示，在于给曲线一个起点：原项目里只有 `eval/run_stage_eval.py --mode no_tools` 用它；
    #计算器版没有评测脚本，它留着是为了让「不给工具」这个对照组随时可以跑


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,     #`*` 这个单独的星号：**"它后面的参数必须用关键字传"**（keyword-only），例：run_agent(q, p, max_steps=8)，不能写 `run_agent(q, p, 8)
    max_steps: int = 6,
    emit: Emit | None = None,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给前端的回调：每完成一步就推一次事件，而不是等整个轨迹跑完才一次性返回。
    现场演示时「看着它一步步想」和「最后蹦出一个 JSON」是完全不同的观感。
    """
    emit = emit or _noop  #没传回调就用空函数
    traj = Trajectory(question=question, mode=provider.name)  #建一条空轨迹，`mode` 来自 `provider.name`（接法在这里区分开）
    started = time.perf_counter()

    #计算器版删掉了「今天几号」的日期注入：算式不涉及「最近」「上个月」这类相对时间，
    #原项目那段 `SYSTEM_PROMPT.format(today=..., weekday=...)` 在这里没有意义
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=max_steps)},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()   #只调**一次**，拿到工具清单。Function Call 模式返回 3 个 schema，CLI 返回 1 个（`run_cli`）

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools]})   #tools优先取 t["function"]["name"]，取不到就取 t["name"]

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools)

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()   #.strip()`：去掉首尾空白
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})   #emit传入的值给main.py做打印
            return traj

        # `msg` 是 SDK 的对象，直接 `messages.append(msg)` 不行——`messages` 里必须是**纯字典**。所以要把对象"翻译"回字典。三个字段一个不能少：id，type，function.name，function.arguments
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
        messages.append({     
            "role": "assistant",   #assistant：模型本身输出的那一方，代表这条消息是大模型（助手）返回给我的消息
            "content": msg.content or "",   #我发给模型：system 指令 + 用户问题 + 工具列表；模型判断：这个问题要调用工具；这时候可能不给一段自然语言回答，即为none
            "tool_calls": [
                {
                    "id": tc.id,    #调用编号。后面的 `tool` 消息要用 `tool_call_id` 对它，**对不上就 400** 
                    "type": "function",   #固定值
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},   # `function.name` / `function.arguments` ：调什么、参数是什么 
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"  #`raw_args`：**这是字符串**，形如 '{"value": 3.5, "from_unit": "km", "to_unit": "mi"}'

            # 参数解析失败本身就是一种「参数幻觉」：模型偶尔会输出不合法 JSON
            import json
            try:
                args = json.loads(raw_args)  #转成json格式，例：{"expression": "(12.5+7.5)*3"}
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name, 
                  "args": args, "raw_args": raw_args})   

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args)   #解析成功 → 交给 provider：Function Call：`registry.dispatch(name, args)`/ CLI：拼命令开子进程
                #`await`：等异步调用完成。多种接法在这里被**统一成一个字典**；就算只有一种方法，想要执行这个协程、拿到结果，就必须用 await provider.call(...)
            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)   #调用Trajectory类的方法add
            emit({"type": "step", "step": step.to_dict()})
            #把工具结果"喂回"模型
            messages.append({
                "role": "tool",   #`role` 必须是 `"tool"`
                "tool_call_id": tc.id,   #`tool_call_id` 必须**精确等于**上面那条 assistant 里对应 `tc.id`，否则 400
                "content": res.get("content", ""),   #`content` 就是tool/messages.py拼出来的那段中文提示词。**它会被原样塞进上下文
            })

        if step_no >= max_steps:
            break

    # 步数用尽：不给模型收尾的机会就白跑了。
    # 实测（compare 两家公司那种题）模型会把步数全花在查数据上，然后被直接掐断，
    # 输出一句「已达到最大步数」，等于这一题完全作废。
    # 正确做法是再给它一次「只准说话、不准调工具」的机会，把已经拿到的整理成答案。
    traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], provider, step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有结果。"""
    closing = messages + [{    #列表相加 = 拼接（新列表，不改原 `messages`）
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经算出的结果回答用户；"
            "算不出来的部分明确说算不出来，不要编造数字。不要再请求调用工具。"
        ),  # 追加的是一条第 `user` 角色消息用 user 角色模拟"系统提示",里面三件事：**已经用完 / 只能用手上信息 / 不许编造**
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)   #`tools=None`：不给工具 → 模型想调也调不了，只能说话; _usage:下划线前缀表示"我知道有这个值但不用它"
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
