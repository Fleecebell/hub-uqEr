# 作业 10：联网搜索 Agent

> 接一个 web search 接口，让 Agent 自己决定搜什么、搜几次。
> 一句话：**联网搜索不是另一种 RAG，它是把检索器换成了搜索引擎的那条 RAG。**

---

## 联网搜索也是 RAG

```
向量 RAG：  问题 → 检索（FAISS/BM25）→ 取回 chunk   → 拼上下文 → 模型生成 → 页码引用
联网搜索：  问题 → 检索（搜索引擎 API）→ 取回网页摘要 → 拼上下文 → 模型生成 → URL 引用
```

换掉的只有「检索器」这一个零件。差别在于：联网没有索引、即搜即用，**常态是多次搜索**。

---

## 目录

```
cod/
├── README.md
├── requirements.txt
├── web_search.py         Search/Fetch 客户端（校验、重试、裁剪、计费）
├── agent.py              Agent 主循环 + 工具 schema + 系统提示词 + CLI
├── run_all.py            批量跑示例题，统计每题搜索次数
├── examples/queries.json 10 条示例题（8 多跳 + 2 单跳对照，带 min_searches 判定标准）
└── outputs/              轨迹 JSON（运行时生成）
```

---

## 怎么跑

```bash
pip install -r requirements.txt
set DEEPSEEK_API_KEY=sk-xxx        # PowerShell: $env:DEEPSEEK_API_KEY="sk-xxx"

python agent.py --list-examples                 # 看题（不联网、不花钱）
python agent.py --example q_doc_billing         # 跑一题
python agent.py --q "英伟达市值首次突破 4 万亿美元是哪天？当天纳指收盘多少？"
python run_all.py --ids q_gold,q_nvda          # 批量
python run_all.py --all                        # 全跑（约 25 次搜索 ≈ 0.12 元）
```

---

## 用的接口

| 用法 | 谁执行搜索 | 能否看到「第几跳搜了什么」 |
|---|---|---|
| 服务端工具 `deepseek_web_search` | 服务端 | 看不到 |
| **Search / Fetch 接口**（本作业） | **你的代码** | **能** |

```
POST https://api.deepseek.com/v1/tools/search
  body: {query(1~128字符), count(1~50), ori_question, need_content}
  → {results: [{title, url, summary, date, site_name, ...}]}

POST https://api.deepseek.com/v1/tools/fetch
  body: {url} → {title, content}   # Markdown 正文，截断到 6000 字
```

计费：成功请求 5 元 / 1000 次（Search、Fetch 各算各的），失败/空结果/超时不计费。
限速：Search 100 QPS、Fetch 25 QPS。

---

## Agent 循环（`agent.py: run()`）

```
        ┌──────────────────────────────────────────┐
        │ messages = [system, user]                │
        └──────────────┬───────────────────────────┘
                       ▼
        ┌──────────────────────────┐
        │ 调模型（带 tools）        │◀──────────────┐
        └──────────┬───────────────┘               │
    有 tool_calls？ │                              │
     ┌─────────────┴─────────────┐                │
    是                           否                │
     ▼                            ▼                │
执行 web_search / fetch_page   直接给答案 → 收尾  │
结果作为 tool 消息喂回 ───────────────────────────┘
```

几处「不写就会出事」的兜底：

| 机制 | 不写会怎样 |
|---|---|
| 步数 / 搜索次数 / 抓取数上限 | 模型「搜不到→换词→再搜」死循环，账单和上下文一起爆 |
| 相同请求去重 | 同一个 query 重复搜，双重计费、重复占上下文 |
| 工具失败当「观察结果」 | 一次 429 或空结果就崩，前几跳白搜 |
| 步数耗尽强制收尾 | 空手结束，前面花的钱白费 |
| 轨迹落盘 | 事后没法回答「它为什么答错」 |
| 客观来源列表 | 答案里的 `[1]` 可能是编的，没人能核对 |

**引用核对是重点**：模型在答案里写 `[1][2]`，同时打印「本次实际检索到的来源列表」，两边对不上就是编的。

---

## 示例题（10 条：8 多跳 + 2 单跳对照）

| 题号 | 类型 | 至少几次 | 为什么一次搜不到 |
|---|---|---:|---|
| `q_doc_billing` | 多段落拼装 | 2 | 计费、QPS、服务端工具在三处文档 |
| `q_gold` | 多源合并 | 2 | 金价和汇率是两个实时数据，还要换算 |
| `q_nobel` | 参数依赖 | 2 | 先知道「谁」，才能拿名字去搜论文 |
| `q_nvda` | 参数依赖 | 2 | 先知道日期，才能搜那天的指数收盘 |
| `q_langchain_migration` | 多站点 | 2 | 迁移说明和 PyPI 两个页面，版本号只能现查 |
| `q_deepseek_v4` | 先证实再取属性 | 2 | 第一跳只确认发布，模型名要再查 |
| `q_llm_pricing` | 多源合并 + 计算 | 2 | 两家定价在两个页面，还要统一口径做差 |
| `q_rag_survey` | 改写重试 | 2 | 限定太窄会空结果，必须换关键词再搜 |
| `q_contrast_author` | 单跳对照 | 1 | 一次就够，搜多了反而说明不会判断 |
| `q_contrast_docs` | 单跳对照 | 1 | 单点事实，一次收手 |

---

## 常见报错

| 现象 | 原因 | 处理 |
|---|---|---|
| TLS 证书校验失败 | 公司/学校网络做 HTTPS 代理 | 换直连网络；或设 `REQUESTS_CA_BUNDLE=根证书`；**不要 `verify=False`** |
| 401 | Key 写错/多了空格/用了别的服务 Key | 检查 `DEEPSEEK_API_KEY` |
| 429 | 超过 QPS | 客户端自动退避重试 |
| 搜索空结果 | 查询太窄/太新/限定词太多 | 不是错误：模型会换词重搜 |
| 模型反复搜同一 query | 模型忘了搜过 | `_cache` 按 `(工具, 参数)` 去重 |
| 答案引用和来源对不上 | 模型编 URL | 对照打印出来的来源列表 |

---

## 可以顺着做的练习

1. 让模型用 `site:` / `after:` / 引号做精确检索，对比加语法与不加的效果。
2. 加「核验」步骤：关键事实要求两个独立来源，冲突时列冲突点。
3. 把搜到的网页落成向量库，做「联网搜一次 + 本地向量复用」的混合 RAG。
4. 用 `min_searches` 当标签，统计「多跳题平均几次解决」「单跳题有没有乱搜」。
5. 换一个模型跑同一批题，看谁会拆问题、谁会重复搜、引用准不准。
