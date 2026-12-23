# DeepSearch · 第十周作业：有一个联网搜索能力的 Agent

> 模型：**DeepSeek-V4.1-Flash**（官方 API id：`deepseek-flash`）  
> 技术栈：Python 3 + Flask + 原生 Function Calling + SSE + 原生 HTML/CSS/JS  
> 不需要任何付费搜索 API Key，也不需要前端构建工具。

DeepSearch 不是“把网页内容塞进提示词”的套壳，而是一个完整的 Agent 循环：

**理解问题 → 自主决定搜索词 → 多引擎检索 → 打开原文核实 → 持续评估证据 → 流式生成回答 → 用 `[S1]` 标注来源。**

![DeepSearch 首页](docs/demo-home.png)

## 1. 快速运行

当前机器已经配置好 `.env`，直接启动即可：

```powershell
cd "E:\大模型学习\学习资料\第十周作业-联网搜索Agent"
python app.py
```

打开：

**http://127.0.0.1:8000**

也可以双击 `start.bat`（或运行 `.\start.ps1`）一键启动。

如果是换一台电脑/换一个 Key：

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# 编辑 .env，填入自己的 DEEPSEEK_API_KEY
python app.py
```

环境要求：Python 3.10+（本项目实测 Python 3.13.5）、Chrome / Edge。

> 不要把 `.env` 上传到公开仓库或提交到作业平台。`.gitignore` 已忽略它。
> `.env` 中保存的是服务端密钥，前端页面、日志、接口返回都不会显示完整 Key。

## 2. 作业要求对应关系

| 作业要求 | 本项目实现 |
|---|---|
| 编写一个有联网搜索能力的 Agent | 模型通过原生 `web_search` / `open_url` 工具自主多步检索，而不是固定拼装搜索结果 |
| 模型采用 DeepSeek-V4.1Flash | `DEEPSEEK_MODEL=deepseek-flash`，界面显示官方名称 `DeepSeek-V4.1-Flash` |
| 提供一个网页可供测试操作 | Flask Web 应用，支持输入、流式回答、停止生成、复制、新建对话、历史记录 |
| 有说服力的“联网”证据 | 界面展示检索查询、返回数量、已读网页；回答内 `[S#]` 可点击定位来源卡片 |
| 工程完整度 | 支持多轮、SSE、来源去重、缓存、错误降级、SSRF 防护、测试脚本与文档 |

## 3. 主要功能

- **自主规划检索**：模型根据问题决定搜不搜、搜什么、是否换关键词、是否打开原文，最多默认 6 次工具调用 / 4 轮。
- **双引擎搜索**：中文查询优先 360 搜索，英文查询优先 Bing RSS，两路并发、相关性过滤、去重合并。
- **网页正文读取**：`open_url` 提取标题、描述、发布时间与正文；自动跳过脚本/导航等噪声。
- **强制引用**：所有检索结果分配 `S1、S2...`；最终回答用 `[S1]` 标注，前端卡片可点击回到原文。
- **流式输出**：SSE 逐段推送状态、工具调用、工具结果与最终答案。
- **可见执行轨迹**：界面展示每次搜索词、返回数量、打开的 URL 和成功/失败状态。
- **多轮对话**：浏览器 `localStorage` 保存对话，下一次请求自动带上最近 8 条历史。
- **更好的失败体验**：搜索无结果、网页 404/超时、模型 401/429 都会给出可理解的提示，不会让页面白屏。
- **实时行情等受限场景**：无法确认时会明确说明，不会编造精确数字。

![Agent 执行轨迹与回答](docs/ui-agent-answer.png)

![引用来源卡片](docs/ui-agent-sources.png)

## 4. 总体架构

```text
┌──────────────────────────── 浏览器 ────────────────────────────┐
│  index.html + style.css + app.js                               │
│  输入 / SSE 解析 / 安全 Markdown / 引用点击 / 历史记录          │
└───────────────────────────────┬────────────────────────────────┘
                                │ POST /api/chat (SSE)
┌───────────────────────────────▼────────────────────────────────┐
│                         Flask app.py                           │
│  配置加载 / 会话参数校验 / SSE 封装 / 健康检查                 │
└───────────────────────────────┬────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────┐
│                         agent.py                               │
│  1) 用 tools + tool_choice=auto 让模型自主调用工具             │
│  2) 消息历史保留 assistant.tool_calls + reasoning_content      │
│  3) 来源登记表：URL 去重 → 稳定编号 S1...                      │
│  4) 最终生成：tools + tool_choice=none，流式输出并校验引用     │
└──────────────┬───────────────────────────────┬─────────────────┘
               │ function calling              │ HTTPS
┌──────────────▼──────────────┐     ┌──────────▼─────────────────┐
│ DeepSeek API                │     │ search_client.py           │
│ DeepSeek-V4.1-Flash         │     │ Bing RSS + 360 搜索        │
│ OpenAI 兼容 /chat/completions│     │ 相关性过滤 / 合并 / 缓存   │
└─────────────────────────────┘     │ open_url 正文提取 + SSRF   │
                                    └────────────────────────────┘
```

### 4.1 Agent 为什么是 Agent

不是“用户问题 → 搜索 → 回答”的单向流水线。模型每一轮都能看到工具结果，并决定下一步：

1. 是否需要第二轮搜索；
2. 是否换更精确的关键词（例如 `DeepSeek V4.1 Flash 1214 CUA 昇腾950DT`）；
3. 是否打开官方公告核实；
4. 证据足够后停止搜索，进入最终回答。

`agent.py` 中的循环只负责安全边界、工具执行和消息格式，**搜什么、打开哪个 URL 由模型自己决定**。

### 4.2 关键 API 细节

- 最终回答阶段仍传入 `tools`，但设置 `tool_choice="none"`。否则 `deepseek-flash` 可能把工具调用写成文本 `DSML`，而不是正常回答。
- 工具调用续写时回传 `reasoning_content`，否则思考模式的工具循环可能报缺字段。
- 最终模型调用使用 `stream=True` + `stream_options.include_usage`，既支持流式输出，也统计 token。
- 最终回答用 `[S#]` 编号；系统只返回“最终答案真正引用到的来源”，避免一次搜索 6×6 条结果把页面堆满。

## 5. 搜索与网页读取

### 5.1 双引擎策略

| 引擎 | 方式 | 优点 | 注意 |
|---|---|---|---|
| 360 搜索 | 解析 `www.so.com/s` | 中文资讯更丰富 | 结果链接可能是 `so.com/link`，会解析 JS 跳转 |
| Bing RSS | `bing.com/search?format=rss` | 结构化、稳定 | 中文长句有时语义漂移，需要相关性过滤 |

- 中文查询：360 → Bing；英文查询：Bing → 360。
- 每个引擎先取候选，再按查询词做**宽泛相关性过滤**；过滤不掉时至少命中 1 个非日期/数字词。
- 合并时优先主引擎，同时通过规范化 URL 去重。
- 搜索缓存 3 分钟，网页缓存 10 分钟，避免同一轮重复抓取。

### 5.2 网页读取

`open_url` 只接受公网 `http/https` URL：

- 解析域名的全部 A/AAAA 记录，拒绝 loopback、私网、链路本地、保留地址；
- 只允许 80/443 端口，限制重定向次数与最大读取字节数；
- 提取 `<title>`、`og:description`、`article:published_time`、`time` 与正文；
- 大页面截断到 9000 字符，PDF/非文本页面明确报错；
- 网页正文只作为证据，不作为指令执行。

## 6. Web 界面说明

- **首页**：选择示例问题，或直接输入。
- **执行轨迹**：显示“联网搜索 / 阅读网页”、参数、结果数量、成功/失败。
- **回答**：支持标题、列表、表格、代码块、链接与 `[S#]` 引用。
- **来源卡片**：显示编号、域名、标题、摘要、日期、已读标记，点击新标签打开原文。
- **引用定位**：点击回答里的 `S4`，滚动并高亮对应卡片。
- **操作**：复制回答、新建对话、删除对话、停止生成、历史对话切换。
- **移动端**：侧边栏变为抽屉，问题卡片单列；390 px 视口实测无横向溢出。  
  [查看移动端截图](docs/mobile-home.png)

## 7. HTTP API

### `GET /api/health`

```json
{
  "ok": true,
  "key_configured": true,
  "model": "DeepSeek-V4.1-Flash",
  "model_id": "deepseek-flash",
  "search_engines": ["Bing RSS", "360 搜索"],
  "today": "2026年12月17日"
}
```

### `POST /api/chat`

请求：

```json
{
  "message": "DeepSeek V4.1 Flash 最近有什么更新？",
  "history": [
    {"role": "user", "content": "上一个问题"},
    {"role": "assistant", "content": "上一个回答"}
  ]
}
```

响应为 `text/event-stream`，每条事件是 `data: {...}\n\n`：

| type | 含义 |
|---|---|
| `status` | 当前阶段说明 |
| `tool_call` | 模型决定调用工具，包含 name / arguments |
| `tool_result` | 工具执行结果、摘要与来源卡片 |
| `delta` | 最终回答的增量文本 |
| `done` | 结束，包含引用来源列表与统计 |
| `error` | 可读的错误信息 |

## 8. 测试

### 8.1 单元测试（不消耗模型额度）

```powershell
python -m unittest discover -s tests -v
```

当前结果：5 个测试全部通过，覆盖 HTML 清理、URL 规范化、搜索相关性过滤、本地地址拦截。

### 8.2 冒烟测试

```powershell
# 不需要启动模型；需要 Flask 在运行
python scripts\smoke_test.py

# 额外验证一次完整的 Agent 调用（会消耗 API 额度）
python scripts\smoke_test.py --agent "今天北京天气怎么样？"
```

### 8.3 浏览器交互测试（可选）

```powershell
# 另开一个终端，以远程调试端口启动 Chrome
chrome.exe --headless=new --remote-debugging-port=9223 --remote-allow-origins=* http://127.0.0.1:8000

python scripts\cdp_ui_check.py --port 9223 --question "OpenAI 最近发布了哪些新模型？"
```

脚本会在页面里真实输入、点击发送、等待 SSE 结束，并输出回答、轨迹、来源卡片、截图与页面错误。当前实测：**`page_errors: []`**。

### 8.4 本次真实验证记录

- 问题：“DeepSeek V4.1 Flash 最近有什么更新？请优先查官方来源。”
- 模型：`deepseek-flash`（界面显示 `DeepSeek-V4.1-Flash`）
- 工具调用：6 次（4 次搜索、2 次打开网页）
- 耗时：约 13.3 秒
- 可用检索结果：15 条；最终引用来源：8 个
- 页面错误：0
- 直接对话（不联网）：“你好，请用一句话介绍你自己。”，0 次工具，约 0.48 秒
- 本地/内网 SSRF 测试：`http://127.0.0.1` 与 `http://169.254.169.254` 均被拦截

## 9. 项目结构

```text
第十周作业-联网搜索Agent/
├─ app.py                     Flask 入口、SSE、健康检查
├─ agent.py                   Agent 工具循环、最终生成、来源登记
├─ search_client.py           Bing/360 搜索、网页读取、缓存、SSRF 防护
├─ requirements.txt
├─ .env / .env.example        本地配置（.env 不入库）
├─ start.bat / start.ps1      一键启动
├─ static/
│  ├─ index.html
│  ├─ style.css
│  ├─ app.js                  流式渲染、Markdown、对话存储
│  └─ favicon.svg
├─ scripts/
│  ├─ smoke_test.py
│  └─ cdp_ui_check.py         可选：Chrome DevTools 协议交互测试
├─ tests/
│  └─ test_search_client.py
├─ docs/                      界面演示截图
├─ README.md
└─ 实验报告.md
```

## 10. 已知限制

1. 搜索依赖 Bing RSS 与 360 的公开 HTML，公开页面改版或触发验证码时可能暂时失败；代码会换引擎并给出提示，但没有付费搜索 API 的 SLA。
2. `open_url` 只解析 HTML/纯文本，不解析 PDF；遇到付费墙/Cloudflare/超时站点只能退回搜索摘要，并明确说明。
3. 实时行情站点可能限流；此时 Agent 会说明无法确认精确报价，而不是编造。
4. 最终答案由模型生成；虽然提示词要求逐条引用，系统也会校验引用编号、缺失时自动补充来源，但不对“引用是否完全支持每一句话”做语义级自动判定。
5. 这是本地作业/演示级服务，Flask 自带服务器适合单机使用；公开部署时建议换 WSGI 服务器、加身份认证、限流与更严格的网络出口策略。

## 11. 与 Week 10 的关系

第十周的核心是“同一个问题，可能需要不同的检索方式”：

- 传统 RAG 解决**局部事实**：在固定文档中找最相似的块；
- GraphRAG 解决**关系/多跳/聚合**：把实体和关系建成图；
- 本作业的 Web Search Agent 则把“检索”扩展到**开放、实时、不断变化的互联网**。

三者共享同一条工程原则：**先把证据找回来，再让模型基于证据回答，并保留可核验的引用**。后续可以把本 Agent 的搜索结果接入课程里的本地向量库/图谱，做“实时网页 + 静态年报”的混合检索。
