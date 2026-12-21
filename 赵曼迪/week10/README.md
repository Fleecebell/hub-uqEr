# 联网搜索 RAG（最小版）

> 一句话：**你问一个问题 → 调搜索接口拿网页结果 → 交给大模型整理成回答（带链接引用）。**
>
> 位置：`D:\AI\week10\week10`　｜　参考：`D:\AI\week10`（原版本地 RAG，未改动）

---

## 1. 它是什么

```
你：DeepSeek 最新模型发布了吗
 ↓
模型：决定调 search_report(query="DeepSeek 新模型 发布 2026")
 ↓
工具：调 Tavily（没有 Key 就回退 Bing）→ 返回 3~5 条「标题 / 站点 / 日期 / 链接 / 摘要」
 ↓
模型：读这些片段，整理成回答，并写明引用
```

**没有本地知识库、没有向量索引、没有图谱**——所有事实都来自当场联网检索。
所以它**能回答任何问题**，但代价是：网页会变、结果不可复现、内容可能过期。

---

## 2. 目录（极小）

```
week10\
├── main.py                     # 命令行入口（只有一种接法）
├── requirements.txt            # 就两个依赖
├── README.md
├── common\
│   ├── llm_client.py           # 调模型（配置全走环境变量）
│   └── trajectory.py           # 轨迹格式（一步 / 一整条）
├── harness\
│   └── react.py               # ReAct 循环
├── modes\function_call\
│   └── runner.py              # 把 schema 交给模型、把 tool_call 转成函数调用
└── tools\
    ├── registry.py             # 工具注册表（只有 search_report）
    ├── rag.py                  # search_report：拼检索词 → 调引擎 → 格式化结果
    └── web_search.py           # 引擎：tavily / serper / bing / searxng + 缓存
```

---

## 3. 装依赖

```powershell
cd D:\AI\week10\week10
python -m pip install -r requirements.txt -i https://mirrors.cloud.tencent.com/pypi/simple --trusted-host mirrors.cloud.tencent.com
```

只需要 `openai` 与 `requests`。

---

## 4. 配两个 Key（都走环境变量，不写进代码）

### ① 大模型 Key（必须）

```bat
setx LLM_API_KEY "sk-你的key"
```

### ② 搜索 Key（推荐博查；不配则自动用 Bing）

```bat
:: 推荐：博查（国内直连、支付宝按次付费、注册送 1000 次）
setx BOCHA_API_KEY "sk-你的key"
```

也可用其它源（设了哪个 Key 就自动用哪个，优先级见下）：

| 变量 | provider | 说明 |
|---|---|---|
| `BOCHA_API_KEY` | bocha | 博查，当前使用 |
| `TAVILY_API_KEY` | tavily | 质量好，但登录域名在国内被 WAF 拦截 |
| `SERPER_API_KEY` | serper | Google 结果 |
| `SEARXNG_BASE_URL` | searxng | 自建实例 |
| （都不配） | bing | 零 Key 兜底 |

**自动选择顺序**：显式 `--provider` > `WEB_SEARCH_PROVIDER` > `TAVILY_API_KEY` > `BOCHA_API_KEY` > `SERPER_API_KEY` > `SEARXNG_BASE_URL` > `bing`。

---

## 5. 跑

```powershell
cd D:\AI\week10\week10

# ① 一键自检（推荐先跑）：体检环境 → 只跑检索 → 跑 Agent → 落盘 outputs/demo_*.json
python run_demo.py "G20峰会有什么看点"                # 完整
python run_demo.py "G20峰会有什么看点" --skip-agent   # 只测检索，不花模型钱

# ② 只验证搜索通不通（可用 --extra 给同一意图的其它说法，最多 2 个）
python tools\rag.py --query "G20峰会 看点" --extra "G20 议程" --extra "G20 峰会 争议" --top_k 3

# ③ 完整问答（要 LLM_API_KEY）
python main.py "DeepSeek 最新模型发布了吗"

# ④ 看完整轨迹 JSON
python main.py "民营经济促进法什么时候施行" --json
```

### 输出长什么样

```
[模式] function_call    [工具] search_report

  → 第 1 步  search_report  {'query': 'DeepSeek 新模型 发布 2026', 'top_k': 5}
    [OK ]   612ms  【网页检索】「…」找到 5 条（来源：tavily，抓取时间：…）
[答案] 据 …（www.deepseek.com，2026-12-05，https://…），DeepSeek …

[统计] 1 步 / 失败 0 次 / 3120ms / token {'prompt': 1820, 'completion': 160}
```

---

## 6. 设计要点（为什么这么写）

| 设计 | 原因 |
|---|---|
| 工具返回必须带「站点 / 日期 / 链接」 | 否则模型只能编一个出处 |
| 「搜不到」与「接口坏了」分开（`empty` vs `exec_error`） | 混成一句"失败"，模型往往会去编 |
| 每条摘要截断 500 字、默认 5 条 | 上下文预算；太多反而被噪声带偏 |
| 同一 query 缓存 10 分钟 | Tavily/博查按次计费，避免重复花钱 |
| 每个域名最多 2 条 + 推广稿垫底 | 实测出现过"整批结果来自同一软文站"，候选池同质化会让模型得出错误结论 |
| 输出里带"来源分布/来源单一"提示 | 让模型自己判断"这批证据够不够可信"，而不是无条件采信 |
| 缺 Key 自动回退 Bing | 今天就能跑，拿到 Key 再升级 |
| `dispatch` 永不抛异常 | 一次工具失败不该打断整条循环 |

---

## 7. 已知限制

1. **网页结果不可复现**：同一 query 隔天结果会变；要做评测，先把 `data.results` 落快照。
2. **Bing 是抓 HTML**：靠正则解析，Bing 改版即失效；只适合零 Key 演示，生产用 Tavily。
3. **"问什么都能答"是双刃剑**：检索永远能返回点什么，模型几乎总会答。已加护栏（空结果明说、强制引用），但仍需人工抽查。
4. **Tavily 免费额度有限**：靠 10 分钟缓存缓解；批量评测请先离线快照。
5. **无本地知识库**：问"某公司 2024 年报里的精确数字"这类问题，网页二手数据可能不准——需要精确数字请另接数据源。

---

## 8. 与 `D:\AI\week10` 原版的区别（一句话）

| | 原版 | 本目录 |
|---|---|---|
| 检索 | 本地 15 份年报 / 10,997 块 / FAISS + BM25 | 联网搜索 API |
| 依赖 | faiss、sentence-transformers、embedding 模型 | 只要 `requests` |
| 体积 | 222 MB（含 PDF 与索引） | 约 30 KB |
| 引用 | 公司 年份 第N页 | 站点 日期 链接 |
| 能答什么 | 年报里的精确事实 | 任何公开信息（时效性更好，精度更低） |
