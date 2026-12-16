# week09 · ReAct Agent Demo（DeepSeek + 手写循环）

用 Python 从零实现一个 agent，不依赖 LangChain 之类的框架：**ReAct 循环自己写，function calling 自己拼 JSON**。
同一道题可以在两种模式下跑，直接对比"文本协议"和"原生工具调用"的差别。

## 快速开始

```bash
cd 丁然/week09
python main.py                                    # 直接进交互模式，敲问题回车就出答案
```

Key 不用配置：程序启动时先看当前进程的 `DEEPSEEK_API_KEY`，读不到就去 `~/.zshrc` / `~/.zprofile` / `~/.bash_profile` 里把 `export DEEPSEEK_API_KEY=...` 那一行解析出来用。全程只读，不生成 `.env`、不复制密钥、不落盘。启动 banner 会显示 Key 来源，例如 `Key：sk-****abcd（来自 /Users/xxx/.zshrc）`。

其他用法：

```bash
python main.py -q "北京现在多少度？换算成华氏度"   # 只问一个就退出
python main.py --mode fc                         # 换成原生 function calling 再交互
python main.py --quiet                           # 只看答案，不打思考轨迹
python main.py --max-steps 8                     # 放宽步数上限，默认 6
```

零第三方依赖，Python ≥ 3.9 直接跑，无需 `pip install`，无需 `source`。

## 目录

```
week09/
├── main.py              CLI 入口：参数解析、banner、日志落盘
└── agent/
    ├── config.py        读环境变量（必要时回落到 shell 配置）取 Key、base_url、max_steps
    ├── llm.py           DeepSeek Chat Completions 客户端（urllib，含重试与错误码翻译）
    ├── tools.py         工具注册表 + calculate / get_current_time / get_weather
    ├── react_agent.py   文本协议 ReAct：system prompt + 正则解析 + 循环
    ├── fc_agent.py      原生 function calling：tools / tool_calls / role="tool"
    └── trace.py         轨迹打印（带颜色）与日志落盘
```

## 两种模式差在哪

| | `--mode react`（默认） | `--mode fc` |
| --- | --- | --- |
| 工具怎么告诉模型 | 拼成文本，塞进 system prompt | `tools=[{type:"function", function:{...}}]` |
| 模型怎么表达"我要调工具" | 输出 `Action:` / `Action Input:` 文本 | 返回结构化 `tool_calls` 数组 |
| 谁来解析 | 我们自己的正则 + `json.raw_decode` | 不用解析，直接读 JSON |
| 结果怎么回填 | 拼成一条 `user: Observation: ...` | `{"role": "tool", "tool_call_id": ...}` |
| 并行调用 | 天然不支持，一次一步 | 一轮可返回多个 tool_call，同时执行 |
| 稳定性 | 依赖模型守格式，会跑偏，需要纠偏重试 | 协议由 API 保证，基本不会跑偏 |

`fc` 模式那次真实运行里，模型在一轮里同时发起了三个工具调用（天气、计算、东京时间），
执行的顺序是代码里的 `for` 循环决定的，不是模型决定的——这点在 `fc_agent.py` 里看得很清楚。

## ReAct 循环长什么样

```
messages = [system(含工具说明书), user(问题)]
while step < max_steps:
    reply = chat(messages)
    if 有 Final Answer:  return            # 收敛
    if 有 Action:
        observation = run_tool(...)        # 我们执行，不是模型执行
        messages += [assistant(原文), user("Observation: " + observation)]
    else:
        回灌格式纠偏提示，最多 2 次        # 模型跑偏时的兜底
超出步数 → 返回"未收敛"，不死循环
```

要点只有三个：**模型不会真的调用函数，它只会输出字符串**；执行发生在我们的代码里；结果必须回填进上下文，模型才"看得见"。

真实轨迹片段（`--mode react`，问题 = 时间 + 天气 + 单位换算）：

```
🧠 Thought · 第 1 步  需要先获取北京当前时间，再查北京天气，最后换算温度。先查时间。
🔧 Action · get_current_time
   {"timezone": "Asia/Shanghai"}
📦 Observation
   {"timezone": "Asia/Shanghai", "date": "2026-12-10", "time": "21:26:04", ...}
...
🧠 Thought · 第 3 步  已拿到摄氏温度 -4.3°C，需要换算成华氏度：F = C × 9/5 + 32。
🔧 Action · calculate
   {"expression": "-4.3*9/5+32"}
📦 Observation
   {"expression": "-4.3*9/5+32", "result": 24.26}
🧠 Thought · 第 4 步  时间、天气、换算结果都已齐全，可以回答。
✅ Final Answer ...
```

每一步的耗时与 token 数会打在同一行，完整轨迹落盘到 `outputs/trace-<mode>-<时间>.log`。

## 三个工具

| 工具 | 参数 | 说明 |
| --- | --- | --- |
| `calculate` | `expression` | `ast` 解析 + 运算符白名单，**不用 `eval`**；拒绝函数调用、变量名、超大指数 |
| `get_current_time` | `timezone`（默认 Asia/Shanghai） | `zoneinfo` 取当地日期、时间、星期 |
| `get_weather` | `city` | Open-Meteo 免费接口，先 geocoding 再取实时天气，无需 Key |

所有工具**只返回字符串、绝不抛异常**，失败也返回 `{"error": "..."}`——因为模型必须"读得到"错误才有机会自我纠正。这是 agent 工具设计和普通函数最大的区别。

安全性上，`calculate` 里 `__import__('os').system('ls')` 会得到 `{"error": "计算失败：不支持的语法节点：Call"}`，不会执行任何代码。

## 设计取舍

- **不用 openai SDK**：直接发 HTTP，`tools` / `tool_calls` / `role="tool"` 三件套在代码里是可见的。想换 SDK，只需替换 `llm.py`。
- **不引 LangChain / AutoGen**：框架会把"解析、执行、回填"藏进抽象层，而这正是这个 demo 要讲的东西。
- **工具定义只有一份**：`tools.py` 里的 `ToolSpec` 同时导出 `openai_tools()` 和 `tools_prompt_block()`，两种模式的工具描述不会漂移。
- **错误分三类处理**：网络/限流可重试（指数退避 1s/2s/4s）；400/401/402 不重试直接报人话；工具内部错误打包给模型自己处理。

## 踩坑记录

1. **非登录 shell 读不到 `~/.zshrc`**：`export DEEPSEEK_API_KEY=...` 写在 `~/.zshrc` 里，但 IDE、图形界面终端、脚本启动的 python 都不会加载它。所以 `config.py` 在进程环境里找不到时，会自己去 shell 配置里解析那一行，省掉手动 `source`（见 `resolve_env()`）。
2. **401 报文里会回显 Key 后四位**，日志里别直接贴完整错误体；本项目用 `mask_key()` 只打 `sk-****abcd`，不暴露完整 Key。
3. **模型偶尔给 Action Input 套 ` ```json ` 代码块**：解析器统一先剥围栏，再用 `json.JSONDecoder().raw_decode` 取对象，能容忍尾部多余文字。
4. **`deepseek-reasoner` 不支持 `tools` 参数**，所以 function calling 模式固定 `deepseek-chat`。
5. **Observation 里中文很长时容易截断注意力**：`trace.py` 打印时截到 600 字，但回填给模型的是完整字符串。

## 可以继续做的

- 加 `max_tokens` / 流式输出，把 Thought 实时打出来；
- 工具加 `read_file` / `search_notes`，接上 week07 的事件抽取结果，做"查本地语料"的 agent；
- 把 `trace.steps` 存成 JSON，画成执行时序图。
