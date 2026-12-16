# USAGE_GUIDE.md — 代码调用与测试指南

> 从「装依赖」到「跑出一次评测」，每个脚本一节。命令都在**项目根目录**（本文件所在目录）执行。
> 一条铁律：**先跑通离线模式，再联网**。教室网络不稳时，离线模式能完整演示三种接入方式。

---

## 1. 环境准备

### 1.1 依赖

```powershell
pip install -r requirements.txt
```

`requirements.txt` 里前六项是运行必需（openai / requests / fastapi / uvicorn / mcp / pydantic）；
`playwright` 与 `pymupdf` 只用于自动截图，不装也能跑 Agent。

### 1.2 配置模型（只认环境变量，代码里不写死）

```powershell
$env:LLM_API_KEY  = "sk-xxxx"                    # 必填；也接受 DEEPSEEK_API_KEY
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 默认值，可省略
$env:LLM_MODEL    = "deepseek-v4-flash"          # 默认值，可省略
```

任意 OpenAI 兼容服务都能用，只改 `LLM_BASE_URL` / `LLM_MODEL` 即可（本地 vLLM 也走这条路）。

两个可选开关：

```powershell
# 某些网关需要额外的鉴权/路由头（JSON 形式传入，不要写进代码）
$env:LLM_EXTRA_HEADERS = '{"X-Model-Provider-Id":"deepseek"}'

# 推理模型先输出一大段思考时会拖慢演示；设为 1 关掉思考
$env:LLM_DISABLE_THINKING = "1"
```

### 1.3 没有 Key 也能验证的部分

以下不花一分钱、不联网：

```powershell
python -m py_compile main.py                     # 语法
python agent_eval/judge/selftest.py              # 判分器自检（必须 10 项全过）
python modes/cli/toolcli.py quote --symbol 600519 --help  # 命令行工具本体
```

---

## 2. 各步骤流程

### 2.1 `main.py` — 一次问答，三种接法

```powershell
# 默认：Function Calling（进程内函数调用）
python main.py "贵州茅台现在股价多少？"

# 多步编排：现价 → 换算成美元
python main.py "贵州茅台现在股价多少？换算成美元是多少钱一股？"

# 换接入方式
python main.py "茅台最近一个月涨了还是跌了？给出首尾收盘价。" --mode cli
python main.py "宁德时代最近有什么新闻？顺便说下现价。" --mode mcp

# 离线模式：工具改为回放录制好的真实响应，不联网、不吃限频
python main.py "茅台现价换算成美元" --mock

# 只输出最终轨迹 JSON（脚本里用）
python main.py "茅台现价多少" --mock --json
```

参数：`--mode {function_call,cli,mcp}`（默认 function_call）、`--max-steps`（默认 8）、`--mock`、`--json`。

**输出怎么读**：

```
[模式] function_call    [工具] get_stock_quote, get_stock_kline, ...
  → 第 1 步  get_stock_quote  {'symbol': '600519'}
    [OK ]   0ms  【行情】贵州茅台(sh600519) 现价 …（来源/时间在最后一行）
[答案] …（模型自己的话，应该复述来源与时间）
[统计] 2 步 / 失败 0 次 / 3179ms / token {'prompt': 1617, 'completion': 152}
```

失败步骤会标成 `[ERR(empty)]` / `[ERR(exec_error)]` / `[ERR(timeout)]` —— 这三种就是课上要讲的「失败三态」。

### 2.2 `modes/cli/toolcli.py` — 可脱离 Agent 单独敲的命令行工具

先用它确认「工具真的能返回数据」，再看 Agent 怎么调它，工具就不再是黑盒。

```powershell
python modes/cli/toolcli.py quote --symbol 600519
python modes/cli/toolcli.py kline --symbol 600519 --start 2026-01-05 --end 2026-03-31
python modes/cli/toolcli.py news --keyword 贵州茅台 --limit 5
python modes/cli/toolcli.py profile --company 贵州茅台
python modes/cli/toolcli.py fx --amount 1478.93 --from CNY --to USD
python modes/cli/toolcli.py announcements --company 贵州茅台
```

约定：业务失败时**退出码非 0**，并把 `error_type=empty|exec_error|timeout` 打到 stderr（CLI 模式靠它还原失败类型）。

### 2.3 `service/app.py` — 一套前端，三种模式

```powershell
uvicorn service.app:app --host 127.0.0.1 --port 8021
# 浏览器打开 http://127.0.0.1:8021
```

页面上能做三件事：切换三种模式、勾选「离线模式」、看逐步轨迹。
失败步骤按类型上色：`出错`（红）/ `空结果`（黄）/ `超时`（紫）；执行中会有三处提示（模型推理中 / 工具执行中 / 失败标记），不会出现「什么都没发生」的空白。

### 2.4 `tools/record_fixtures.py` — 重新录制离线样例

```powershell
python tools/record_fixtures.py           # 覆盖录制
python tools/record_fixtures.py --merge   # 只补缺的
```

产物是 `tools/fixtures.json`（当前 22 条，含真实失败态）。注意回放匹配规则：参数完全相同 → 参数是样例子集 → 同实体不同参数；**不同实体绝不互相顶替**，样例库里没有就明确说没有。

### 2.5 `eval/run_stage_eval.py` — 逐题跑评测并出报告

```powershell
python eval/run_stage_eval.py                  # 开发集 32 条 · Function Call
python eval/run_stage_eval.py --mode cli       # 换接入方式
python eval/run_stage_eval.py --mode mcp
python eval/run_stage_eval.py --mode no_tools  # 对照组：不给工具（基线 0 分从这里来）
python eval/run_stage_eval.py --limit 4        # 只跑前 4 条（调脚本用）
python eval/run_stage_eval.py --only L3-02,L4-06
python eval/run_stage_eval.py --cases probe    # 探针集 8 条（最终验收才跑）
```

脚本内部强制 `TOOLS_MOCK=1`：评测必须走离线样例，否则同一条题会因为接口抖动而今天过、明天不过。

产物：`outputs/eval/<cases>_<mode>_<时间戳>.json`（逐题明细）与同名 `.md`（给人看的报告）。

报告里三个必看的地方：两个总分（基础分 / 可靠分）、逐级通过率、溯源率与编造题数。

### 2.6 `eval/message_style_compare.py` — 错误消息三档对照

```powershell
python eval/message_style_compare.py                       # 三档全跑（12 次运行）
python eval/message_style_compare.py --styles terse,full   # 只跑两档
```

四个场景（真实空结果 / 注入超时 / 注入 503 / 注入空区间）× 三档措辞，统计：原样重试次数、编造数字处数、平均步数。
产物：`outputs/eval/message_style_<时间戳>.json`。

想手动看某一档的效果，直接用环境变量：

```powershell
$env:MESSAGE_STYLE = "terse"   # terse | plain | full（默认）
python main.py "查一下代码 sh999999 的行情" --mock
```

### 2.7 `agent_eval/judge/selftest.py` — 判分器自检

```powershell
python agent_eval/judge/selftest.py
```

10 条故意做错的轨迹（编造数字、没调工具、调错工具、参数错、绕路、错误建议、失败后编造……）必须**全部判失败**。
跑不通就先修判分器，再看评测分数 —— 尺子先可信，分数才有意义。

---

## 3. 作为模块调用

### 3.1 最少三行：跑一次问答

```python
import asyncio
from harness.react import run_agent
from modes.function_call.runner import FunctionCallProvider

traj = asyncio.run(run_agent("贵州茅台现在股价多少？", FunctionCallProvider()))
print(traj.final_answer)
for s in traj.steps:
    print(s.step, s.tool, s.args, s.latency_ms, s.ok)
```

### 3.2 写一个自己的 Provider（接入新工具的方式）

Provider 只有两个方法，换成任何执行方式都不需要动循环：

```python
class MyProvider:
    name = "my_mode"

    # ① 给模型看的工具清单（OpenAI tools 格式）
    def openai_tools(self):
        return [{
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "查询当前时间。问「现在几点」时用这个。",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }]

    # ② 执行一次调用：必须返回 {ok, content, error_type, latency_ms}
    async def call(self, tool_name, args):
        if tool_name != "get_time":
            return {"ok": False, "content": "没有这个工具", "error_type": "exec_error", "latency_ms": 0}
        from datetime import datetime
        return {"ok": True, "content": f"【时间】{datetime.now():%Y-%m-%d %H:%M}",
                "error_type": None, "latency_ms": 1}
```

关键约定：**`content` 就是给模型看的提示词**，失败时也要写成三要素（发生了什么 / 为什么 / 下一步），
不要返回异常堆栈。

### 3.3 单跑一个工具

```python
from tools import registry
r = registry.dispatch("get_stock_quote", {"symbol": "600519"})
print(r["ok"], r["error_type"], r["content"])   # content 就是模型会看到的那段话
```

---

## 4. 调试与常见问题（FAQ）

**Q1：报「配置错误：未配置 API Key」**
设 `LLM_API_KEY`（或 `DEEPSEEK_API_KEY`）。`main.py` 会在启动时预检，缺 Key 直接打印设置方法并返回退出码 **2**（不是抛 traceback）；
服务端 `service/app.py` 同样会把这个错误推给前端显示。

**Q2：报「网络错误：APIConnectionError」或 SSL / 证书 / 连接被重置（`SSLEOFError`）**
公司网络常对 `api.deepseek.com` 做 TLS 中间人，这不是代码问题。`main.py` 把这类错误单独识别并给出提示，退出码 **3**。
换网络，或改用任意 OpenAI 兼容网关（配 `LLM_BASE_URL` + `LLM_EXTRA_HEADERS`）。

**Q3：模型一直调工具、最后说「已达到最大步数」**
`--max-steps` 太小或题目需要更多步。调到 8~10；循环在步数用尽后会再给一次「只说话不调工具」的收尾调用，所以正常情况不该只输出这一句 —— 若仍如此，检查 `harness/react.py` 的 `_forced_summary` 是否被改动。

**Q4：离线模式下说「离线样例库里没有…」**
样例库只覆盖主线五家公司与常见问法。换成样例库里的标的，或联网跑（去掉 `--mock`）。

**Q5：改了错误消息的措辞，离线回放却没变化**
回放返回的是 fixture 里**录制好的成品文案**，不经过 `messages.py`。要看措辞效果，走真实接口（去掉 `--mock`）或走失败注入（`eval/message_style_compare.py`）。

**Q6：CLI 模式说「命令被拒绝」**
子命令不在白名单里。可用：`quote / kline / news / profile / fx / announcements`。
这也是安全检查点：让模型去执行 `rm -rf` 时，就该看到这条消息。

**Q7：MCP 模式调用失败 / 子进程收不到环境变量**
`stdio_client` 在 `env=None` 时只传一个过滤后的安全子集（`TOOLS_MOCK`、`TOOLS_FORCE_ERROR` 都不在里面）。
本项目已显式 `env=dict(os.environ)`；自己改代码时别去掉这一行。

**Q8：评测分数每次跑都不一样**
正常。32 条题一题 3.1pp，同一条题模型偶尔多绕一步就掉一题。报告区间或跑三次取均值，别盯着单次结果下结论。

**Q9：`selftest.py` 有项目失败**
说明判分器被改松了（或题集字段变了）。先修判分器，再信任任何评测分数。

**Q10：服务页面上两个请求互相干扰**
`mock` 开关目前走环境变量，多人并发会互相覆盖。单人演示没问题；要多人用，把开关改成按请求传参。

---

## 5. 产物路径速查

| 产物 | 路径 | 说明 |
|---|---|---|
| 逐题评测明细 | `outputs/eval/<cases>_<mode>_<时间戳>.json` | 含每一步的 thought/tool/args/observation |
| 评测报告 | 同名 `.md` | 两个总分、逐级通过率、过程/结果指标 |
| 四组统一重跑 | `outputs/eval/final_20261130/` | 本阶段结论所用的那一次 |
| 评测控制台日志 | `outputs/eval/final_20261130/final_20261130_console.log` | 命令行逐题输出（与上面的报告同源） |
| 三档措辞对照 | `outputs/eval/message_style_<时间戳>.json` + `message_style_console.log` | 重试次数 / 编造数 / 平均步数 |
| 离线样例 | `tools/fixtures.json` | 22 条录制响应，含失败态 |
| 前端截图 | `outputs/ui_*.png` | 三种模式、失败态、离线角标 |
| 轨迹结构定义 | `common/trajectory.py` | 三种接法共用 |

> 交付前请删掉 `__pycache__`：字节码里会残留旧代码字符串（例如改过提供商名之后），
> 会让「全量扫描 0 命中」这个验收结论失效。

