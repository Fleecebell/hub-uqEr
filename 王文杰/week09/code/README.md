# 八斗投研工作台 · 第 9 周代码

> **Agent = Model + Harness**：模型负责想，harness 负责让它能看、能动手、记得住、有据可查。
> 这一周的产物是 harness 的第一块——**工具层 + 循环**：一个能跑、能被评测、轨迹能回放的 Agent。

---

## 这套代码在证明什么

一句话：**Agent 的循环逻辑与工具的接入方式无关。**

同一个 `harness/react.py`、同一套工具、同一份轨迹格式，只换一个 `ToolProvider`，
就能分别驱动「进程内函数调用」「子进程命令行」「跨进程 MCP 协议」。
三种方式共用一套前端，前端不认识这三个概念，只认识「一步」长什么样。

评测里的那组对照更直接：**同一个模型、同一批 32 条题，不给工具时基础分 0%**；
接上工具后 Function Call 31/32、MCP 31/32，溯源率 96–98%。

---

## 快速开始

### 1. 环境

```powershell
pip install -r requirements.txt
```

### 2. 配置模型（只认环境变量，代码里不写死）

```powershell
$env:LLM_API_KEY  = "sk-xxxx"                    # 必填；也接受 DEEPSEEK_API_KEY
$env:LLM_BASE_URL = "https://api.deepseek.com"   # 默认值，可省略
$env:LLM_MODEL    = "deepseek-v4-flash"          # 默认值，可省略
```

任意 OpenAI 兼容服务都行（含本地 vLLM），只改 `LLM_BASE_URL` / `LLM_MODEL`。
个别网关需要额外请求头时用 JSON 传：`$env:LLM_EXTRA_HEADERS = '{"X-Key":"..."}'`。

### 3. 三种接法各跑一次

```powershell
python main.py "贵州茅台现在股价多少？换算成美元是多少钱一股？" --mode function_call
python main.py "茅台最近一个月涨了还是跌了？给出首尾收盘价。"      --mode cli
python main.py "宁德时代最近有什么新闻？顺便说下现价。"             --mode mcp
```

### 4. 断网也能跑（离线样例 + 失败注入）

```powershell
python main.py "茅台现价换算成美元" --mock
```

工具改为回放 `tools/fixtures.json` 里**联网录制的真实响应**（22 条，含真实失败态），
所有回放内容都带 `[离线样例]` 前缀，不会和实时数据混淆。
匹配规则从严到宽：参数完全相同 → 参数是样例子集 → 同实体的不同参数；
**不同实体之间绝不互相顶替**——查「宁德时代」绝不会返回茅台的简介，样例库里没有就明确说没有。

### 5. 起界面看轨迹

```powershell
uvicorn service.app:app --host 127.0.0.1 --port 8021
# 浏览器打开 http://127.0.0.1:8021
```

顶部切换三种模式，中间是逐步轨迹（Thought → 工具与参数 → 观察）。
失败步骤按类型上色：`出错`（红）/ `空结果`（黄）/ `超时`（紫）；执行中有三处提示，不会出现「什么都没发生」的空白。

### 6. 跑一次评测

```powershell
python eval/run_stage_eval.py                  # 开发集 32 条 · Function Call
python eval/run_stage_eval.py --mode no_tools  # 对照组：不给工具
python agent_eval/judge/selftest.py            # 判分器自检（必须 10 项全过）
```

---

## 工具清单（全部无需 API Key）

| 工具 | 数据源 | 实测延迟 | 这一层的考点 |
|---|---|---|---|
| `get_stock_quote` | 新浪 → 腾讯（自动降级） | 17–211 ms | 代码归一（`600519` / `sh600519` / `贵州茅台`） |
| `get_stock_kline` | 新浪 K 线 → 东方财富 | 300–900 ms | 日期格式、区间为空、跨月边界 |
| `search_news` | 东方财富新闻 | 190 ms | 定性信息；返回长度纪律 |
| `get_company_profile` | 维基百科 REST | 332 ms | 别名消歧、404 |
| `convert_currency` | Frankfurter | 约 2.3 s | 慢接口，天然适合超时演示 |
| `get_city_high_company` | 新浪行情中心·地域板块 | 151 ms | 城市→省份两级映射；国标行政代码；省级口径偏差 |
| `list_announcements` | 巨潮资讯 | 389 ms | 只有标题、读不到正文（下一块能力从这里接） |

这些都是**网页内部接口，不是官方 API**，会限频、会改路径。代码里做了多源降级、超时、重试，
并在重试前丢弃连接池（对方会主动断开空闲连接）。

---

## 扩展工具：`get_city_high_company`（新增）

**提问形态**：「宝鸡市值最高的上市公司是哪家？」「陕西最大的上市公司是谁？」

**数据源**：新浪行情中心「地域板块」节点

```
https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData
  ?node=diyu_610000&sort=mktcap&asc=0&num=1
```

- `node=diyu_<6位>` —— 地域板块节点，代码即**国标行政区划代码**（61=陕西、44=广东）
- `sort=mktcap&asc=0` —— 按总市值降序
- `num=1` —— 只取第一条，即该省市值最高的一家
- 返回字段：`symbol`（含市场前缀）、`name`、`mktcap`（单位**万元**，需 ×1e4 转元）、`trade`

**实现要点**：

1. **两级映射**：城市 → 省份 → 地域节点。
   `_CITY_TO_PROVINCE` 由阿里云 DataV 行政区划数据生成，共 **385 条**，
   覆盖全部地级市、自治州、地区、盟；`PROVINCE_NODE` 是 31 个省级节点。
   所以「宝鸡」「咸阳」「苏州」「东莞」都能落到本省，不会直接报「不支持」。
2. **单次请求**：服务端按板块过滤 + 市值排序 + 只返回 1 条，
   客户端不做任何筛选。实测 151 ms。
3. **省级口径必须说清**：地域板块只到省级，「宝鸡」查到的是陕西省的结果。
   返回消息的 `note` 里强制透出
   「按「陕西」全境筛选，不严格等于「宝鸡」市区内的排名」——
   否则模型会把这个答成「宝鸡市值最高的是 XX」，而 XX 可能在西安。
4. **失败三态分离**：地名映射不到 → `empty`；接口请求失败 → `timeout` / `exec_error`。
   两者绝不能混，否则模型会把「接口挂了」答成「没有这个城市」。

**已知限制（如实记录）**：

| 问题 | 表现 | 处理 |
|---|---|---|
| 地域只到省级 | 「宝鸡」返回陕西省结果 | 返回消息里显式说明口径 |
| 不含行业字段 | `industry` 只能填「未提供」 | 新浪地域节点没有该字段，不额外请求补 |
| 无直辖市细分 | 「浦东新区」等区县不在映射表 | 生成映射时已剔除区/县，只保留地级市及以上 |
| 无离线样例 | `--mock` 下仍走真实请求 | 可用 `record_fixtures.py --merge` 补录 |

> **演进记录**：最初用东财 `push2.eastmoney.com`，靠 `f102` 板块字段 + 翻页扫描全市场。
> 问题是该接口限频极激进（连续请求即 `RemoteDisconnected`，失败耗时 33 s），
> 且板块代码 `BKxxxx` 无法事前确认。改用新浪地域节点后：请求次数 60+ → 1，
> 延迟 33 s（失败）→ 151 ms（成功），板块代码换成国标行政代码，不再需要猜。

**三种接入方式均已打通**：

| 模式 | 改动位置 |
|---|---|
| Function Call | 仅需 `registry.py` 登记，Provider 自动暴露 |
| CLI | `toolcli.py` 加子命令与映射；`runner.py` 加白名单与命令说明 |
| MCP | `server.py` 加 `@mcp.tool()`，docstring 自动转 description |

---

## 一条设计约定：工具返回内容 = 提示词

工具返回会被原样拼进上下文，直接决定模型下一步调什么、传什么参数、说不说真话。
所以六道工具的消息全部由 `tools/messages.py` 统一构造，四条硬规则：

1. 错误消息三要素：**发生了什么 / 为什么 / 下一步怎么办**；
2. 「查不到」（`empty`）与「接口坏了」（`exec_error`）必须分开措辞，否则模型会去编；
3. 成功消息必带**单位 / 时间 / 来源**，缺一样模型就自己补，而它补的往往是错的；
4. 长列表必须截断并说明「共多少条」。

参数错误额外要求给出**正确写法示例**——只说「格式错了」等于让模型猜，它会原样重发。

想看「换措辞会怎样」，用环境变量切档位，不用改代码：

```powershell
$env:MESSAGE_STYLE = "terse"    # terse | plain | full（默认）
python main.py "查一下代码 sh999999 的行情" --mock
```

三档的对照实验见 `eval/message_style_compare.py`，结论写在 `ARCHITECTURE.md` 第 4.4 节。

---

## 课上要演示的失败三态

| 类型 | 复现方式 | 为什么值得演示 |
|---|---|---|
| `empty` | 查 `sh999999` | 返回空字符串但 **HTTP 200**，不报错。最容易被当成成功 |
| `exec_error` | 无效代码走东财 / 注入 503 | 直接抛连接异常；与「查不到」必须区分 |
| `timeout` | 汇率接口 + 短超时 / 注入 5 s | 2.3 s 已接近超时线 |

离线模式下用注入让失败**确定发生**，L3 的分数才可复现：

```python
from tools import mock_store
mock_store.set_force_error({"tool": "get_stock_quote", "kind": "timeout"})
```

---

## 目录

```
code/
├── main.py                     # 命令行入口（三种模式 + 离线开关）
├── common/                     # LLM 客户端、统一轨迹格式
├── tools/                      # 七个工具 + 消息构造器 + 离线回放/失败注入
├── harness/react.py            # ReAct 主循环（三种接法唯一实现）
├── modes/                      # 三种接法：function_call / cli / mcp
├── service/                    # FastAPI + SSE + 单文件前端
├── eval/                       # 评测运行器 + 消息三档对照实验 + 评测设计说明
├── agent_eval/                 # 32 条开发集 + 8 条探针 + 规则判分器 + 自检
└── outputs/                    # 评测结果与前端截图
```

---

## 已知限制

- 行情数字实时变化，**截图与文档不要写死价格**；离线样例的时间戳是录制那一刻。
- 免费接口随时可能失效（实测遇到过东财断连、维基百科 429），关键工具都有备份源，也可切离线模式。
- `get_city_high_company` 走新浪地域板块（单次请求，实测 151 ms），但**地域只到省级**：
  问「宝鸡」返回的是陕西省市值最高的公司。该口径写在返回消息的 `note` 里，
  不能省——否则模型会把答案当成宝鸡市区排名。
- `service/app.py` 的离线开关走环境变量，单人演示没问题；多人并发要改成按请求传参。
- 32 条题一题 3.1pp，同一实现多次重跑会晃 1–3 题，报告结果请给区间而不是单次值。
