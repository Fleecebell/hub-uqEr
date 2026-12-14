# week9 · 天气助手的三种调用方式

把 `weather_agent.py` 的天气能力包装成 **harness（工具层）**，让 DeepSeek 通过三种方式调用：
**Function Call / MCP / CLI**。

```
                    ┌──────────────┐
   CLI  ───────────→│              │
   Function Call ──→│  tools/      │──→ weather_agent.py（业务逻辑）
   MCP ───────────→│  weather.py  │
                    └──────────────┘
```

## 环境（先跑这一步）

```bash
python check_env.py
```

会打印**当前解释器路径**和缺什么，缺依赖时直接给出可复制的安装命令。

### 常见报错：`No module named 'mcp'`

说明当前 `python` 和你装包的 `python` 不是同一个。本机实测：

| 解释器 | mcp |
|---|---|
| `/opt/anaconda3/bin/python`（3.14） | 已装 |
| `/opt/anaconda3/envs/py312/bin/python`（3.12） | 已装 |

如果换环境报缺包，按 `check_env.py` 打印的解释器装一次即可：

```bash
<你的解释器> -m pip install mcp openai httpx
```

> `mcp` 只被 MCP 模式使用；`--mode cli` 和 `--mode fc` 不需要它，
> 可以先跑这两种确认其它部分正常。

### mcp 版本兼容

代码同时支持 1.x 和 2.x：

| 版本 | 服务器入口 | 工具 schema 字段 |
|---|---|---|
| 1.x | `mcp.server.fastmcp.FastMCP` | `inputSchema` |
| 2.x | `mcp.server.mcpserver.MCPServer` | `input_schema` |

两个差异都在代码里做了兼容，不需要改代码或锁版本。

## 快速开始

```bash
pip install -r requirements.txt

# 配置 Key（二选一）
echo 'DEEPSEEK_API_KEY=sk-xxx' > .env    # 或 export DEEPSEEK_API_KEY=sk-xxx

# 三种方式
python main.py --mode cli --city 宁德
python main.py --mode fc  --query "宁德今天天气怎么样？适合出门吗"
python main.py --mode mcp --query "上海明天天气如何？要带伞吗"
```

## 一、harness 是什么

`tools/weather.py` 是唯一的工具层，对外只暴露两样东西：

```python
TOOL_SPECS      # 给 LLM 看的说明书（JSON Schema）
call_tool()     # 名字 + 参数字典 → 执行 → 字符串结果
```

**关键设计**：工具永不抛异常，失败也返回可读文本。
因为 LLM 需要"看懂失败原因"才能自我纠正——这是 Agent 与普通函数调用的分界。

四个工具，两种粒度：

| 工具 | 粒度 | 用途 |
|---|---|---|
| `get_weather(city)` | 粗 | 一次拿到完整报告 |
| `get_weather_trace(city)` | 粗 | 附内部决策轨迹，排查"为什么没查到" |
| `geocode_city(city)` | 细 | 城市名 → 经纬度（含地名消歧） |
| `get_forecast(lat, lon)` | 细 | 经纬度 → 天气 |

细粒度的存在是为了对比：**粗粒度让模型一步到位，细粒度让模型自己编排**。

## 二、三种调用方式

### ① CLI（无 LLM）

```bash
python main.py --mode cli --city 宁德
python main.py --mode cli --tool geocode_city --args '{"city":"宁德"}'
```

参数由人给，路径写死。这是**基线**——用来看清 Agent 帮我们省掉了什么。

### ② Function Call（LLM + 本地工具）

```bash
python main.py --mode fc --query "宁德今天天气怎么样？适合出门吗"
```

```
user 问题 + tools schema → DeepSeek → tool_calls
     ↑                                   ↓
     └──── 工具结果回填 ←──── 本地函数执行
```

工具说明书在**请求里**随 prompt 发过去。

### ③ MCP（LLM + 独立服务进程）

```bash
python main.py --mode mcp --query "上海明天天气如何？要带伞吗"
```

```
拉起 mcp_server.py 子进程
  → initialize → list_tools（拿到 schema）
  → schema 转 OpenAI 格式喂给 LLM
  → LLM 要调工具 → session.call_tool → 结果回填 → 再问 LLM
```

工具说明书由**独立进程**提供，客户端运行时才发现有哪些工具。

## 三、核心区别

| 维度 | CLI | Function Call | MCP |
|---|---|---|---|
| 谁决定调什么 | 人 | LLM | LLM |
| 工具 schema 在哪 | 无 | 本地代码 | 独立服务 |
| 工具执行在哪 | 本进程 | 本进程 | 子进程 |
| 换工具要改代码吗 | 要 | 要 | **不用**（服务端改） |
| 能否跨语言复用 | 否 | 否 | **能** |
| 首次调用延迟 | 最低 | 中 | 中（多一次进程握手） |

## 四、目录结构

```
week9/
├── check_env.py            环境自检
├── weather_agent.py        业务逻辑（已有，未改动）
├── config.py               API Key / 模型 / max_steps
├── main.py                 统一入口（--mode cli|fc|mcp|all）
├── mcp_server.py           MCP 服务端（FastMCP）
├── tools/
│   └── weather.py          harness：4 个工具 + schema + dispatch
├── common/
│   ├── llm_client.py       DeepSeek 客户端（OpenAI 兼容）
│   └── trajectory.py       轨迹记录
├── harness/
│   └── react.py            Function Calling 循环
└── modes/
    ├── cli_mode.py         方式一
    ├── function_call_mode.py  方式二
    └── mcp_mode.py         方式三
```

## 五、Agent 循环长什么样

`harness/react.py` 的核心只有十几行：

```python
for step in range(max_steps):
    msg = llm.chat(messages, tools=tools)
    if not msg.get("tool_calls"):
        return msg["content"]            # 模型不再要工具 → 结束
    messages.append({"role": "assistant", "tool_calls": msg["tool_calls"]})
    for call in msg["tool_calls"]:
        result = dispatch(call["function"]["name"], args)
        messages.append({"role": "tool", "tool_call_id": call["id"],
                         "content": result})
```

三个要点：

1. **assistant 的 `tool_calls` 必须原样回填**，否则下一轮上下文不合法
2. **`tool_call_id` 必须对上**，模型靠它把结果和请求配对
3. **必须有 `max_steps` 兜底**，否则模型可能无限调用

## 六、实测输出

CLI：

```
[CLI] 直接调用 get_weather({"city": "宁德"})
【中国 福建省 宁德市】天气报告
坐标：26.66°N, 119.52°E
当前天气：阴天
  温度：13.8°C   相对湿度：74%   风速：6.3 km/h
```

Function Call（轨迹）：

```
[1] tool  get_weather   {"args": {"city": "宁德"}, "result": "【中国 福建省 宁德市】…"}
[2] final answer        {"text": "宁德今天阴天，13.8°C…建议今天出门顺便备好雨具"}
```

MCP（轨迹）：

```
[MCP] 发现 4 个工具：['get_weather', 'geocode_city', 'get_forecast', 'get_weather_trace']
[1] tool  get_weather   {"args": {"city": "上海"}, "result": "【中国 上海市 上海】…"}
[2] final answer        {"text": "明天有中毛毛雨，建议带伞…"}
```

失败路径（工具不抛异常，模型自己解释）：

```
工具返回「未找到城市 '阿斯嘉特'」…你可以换成中文正式名称再试
```

## 七、踩坑记录

| 问题 | 原因 | 解决 |
|---|---|---|
| `ModuleNotFoundError: mcp.server.fastmcp` | mcp 2.x 把 `FastMCP` 改名 `MCPServer` | 服务端 try/except 兼容两版 |
| `'Tool' object has no attribute 'inputSchema'` | 2.x 改成 `input_schema` | 取值时两者都试 |
| 子进程 import 失败 | 工作目录不在项目根 | 服务端把 ROOT 插入 `sys.path`，客户端传 `PYTHONPATH` |
