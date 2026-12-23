# 八斗投研工作台 · 第 10 周：知识层

> **同一批年报，做两套索引**：一套回答「这个数是多少」，一套回答「它们之间是什么关系」。

---

## 这套代码在证明什么

- **单点事实**交给检索（向量 / BM25 / RRF）：Ev@5 **93%**
- **多跳、聚合、时序、否证**交给图谱：图题 **10/10**，同样 10 题交给检索只有 **3/10**
- 还证明了一件反直觉的事：**修对数据 ≠ 指标变好**。表格截断与拆断数字都修到 0 之后，
  混合检索的 Hit@5 反而从 71% 掉到 57%——因为表格块变多、候选池变大，召回被稀释。

一句话结论：**不是图比检索强，是两类问题需要两种索引。**

---

## 联网年报投研工作台

[查看详细修改说明和逐步验证命令](ONLINE_RAG_VERIFICATION.md)。

联网入口会搜索公开网页，并按公司和报告年度查询巨潮资讯。找不到公告时，使用搜索 API 补找官方站点的 PDF。成功下载和解析的同一批 PDF 自动生成 FAISS/BM25 文本索引和关系图。每次就绪的索引保存在 `data/online/<快照ID>/`，相同年报版本和 Embedding 配置可复用快照。

### 在 PyCharm 的 PowerShell 终端运行

在 `code` 目录打开终端，按实际服务商填写环境变量。搜索 Key 和生成 Key 不能替代 Embedding Key。

```powershell
python -m pip install -r requirements-online.txt

$env:WEB_SEARCH_PROVIDER = "bocha"
$env:BOCHA_API_KEY = "你的博查 Key"

# OpenAI 兼容 Embedding。默认走 https://api.openai.com/v1。
$env:EMBEDDING_API_KEY = "你的 Embedding 服务 Key"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
# 使用其他兼容服务时，按其文档设置 EMBEDDING_BASE_URL、EMBEDDING_MODEL。
# 可用 EMBEDDING_BATCH_SIZE 设置每次请求的最大条数，默认 16。

$env:LLM_API_KEY = "你的生成模型 Key"
# 其他兼容模型服务可设置 LLM_BASE_URL 和 LLM_MODEL。

python main.py "萤石网络 2024 年营业收入是多少？" --mode online --route text --years 2024
python main.py "萤石网络与海康威视 2023 到 2025 年的关联交易金额怎么变化？" --mode online --route graph --graph-op related
python main.py "萤石网络最近披露的公告" --mode online --route web --evidence-only
```

换成 Tavily 时，将 `WEB_SEARCH_PROVIDER` 设成 `tavily`，并设置 `TAVILY_API_KEY`。课上五家以外的 A 股公司可以通过 `--codes 600519` 指定。可以用 `--json` 查看完整证据和图谱结果，用 `--evidence-only` 跳过生成模型。单独搜索网页时只需要搜索 API Key。

国内兼容向量服务也可用阿里云百炼。例如北京地域配置如下。将业务空间 ID 和 Key 换成自己的值。参见 [百炼 OpenAI 兼容 Embedding 文档](https://help.aliyun.com/zh/model-studio/embedding-interfaces-compatible-with-openai/)。

```powershell
$env:EMBEDDING_API_KEY = "你的百炼 Key"
$env:EMBEDDING_BASE_URL = "https://你的业务空间ID.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
$env:EMBEDDING_MODEL = "text-embedding-v4"
$env:EMBEDDING_BATCH_SIZE = "10"
```

也可以从同一个终端运行 `python -m uvicorn service.online_app:app --host 127.0.0.1 --port 8000`，打开 [联网年报工作台](http://127.0.0.1:8000)。页面提供年报文本、图谱、两路同时查询和网页搜索，也可直接查看证据与年报下载范围。

首查的耗时取决于 PDF 体积、数量和远程 Embedding 延迟。PDF 解析、分块、FAISS/BM25 建索引和规则抽关系由程序在收到请求时执行，无需提前准备课程索引。图谱沿用课程规则，覆盖控股、交易和太极股份年报披露的中国电科名单。页面列出缺失的年报。图里找不到边时，结论只限已抽取到的证据。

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
个别网关要额外请求头时用 JSON 传：`$env:LLM_EXTRA_HEADERS = '{"X-Key":"..."}'`。

**Embedding 一律本地推理**，不调用云端 API。模型放在 `pretrain_models/` 下
（本课共用目录是 `八斗课程/pretrain_models/`，代码会向上逐级查找）；要指到别处设 `PRETRAIN_ROOT`。

需要的模型：

| 模型 | 维度 | 用途 |
|---|---|---|
| `Qwen3-Embedding-0.6B` | 1024 | 默认 embedding |
| `bge-small-zh-v1.5` | 512 | 轻量备选（`--model bge-small`）；RAGAS 内部相似度也用它 |
| `bge-reranker-base` | — | 可选精排；**本包未附带、也未启用**（缺失时自动降级为不精排） |

### 3. 索引（交付包已带，可直接用）

`data/cetc/index_qwen3/` 已建好（FAISS + BM25 + 分块元数据，约 84 MB），拿到就能跑。
需要重建时：

```powershell
python knowledge/index.py --corpus data/cetc --model qwen3
```

> 换了 embedding 模型必须重建：维度与相似度分布都变了，旧索引对不上。
> 想从头走一遍：`parse.py` → `chunk.py` → `index.py`（原始 PDF 已随包提供）。

### 4. 检索一条试试

```powershell
python knowledge/retrieve.py --query "萤石网络2024年的营业收入是多少" --company 萤石网络 --year 2024 --mode vector
python knowledge/retrieve.py --query "主要会计数据" --mode hybrid --top_k 3
```

### 5. 跑评测

```powershell
# 检索层（秒级、不调 LLM）
python eval/rag_eval.py --mode vector --skip-generate
python eval/rag_eval.py --mode bm25   --skip-generate
python eval/rag_eval.py --mode hybrid --skip-generate

# 生成层（每题一次 LLM）
python eval/rag_eval.py --mode vector

# 图题（四类，含向量对照）
python eval/graph_eval.py --compare-rag

# RAGAS 对照（需额外 pip install ragas，慢、花钱）
python eval/ragas_compare.py --limit 3
```

### 6. 基准（讲「要不要上向量库」「优化该往哪放」时用）

```powershell
python knowledge/bench_index.py     # Flat / IVF / HNSW / PQ
python knowledge/bench_chroma.py    # Chroma 嵌入式（无需服务）
python eval/bench_latency.py        # 一次查询的时间花在哪
```

---

## 语料

中电科系 5 家 × 2023–2025 = **15 份年报，3,525 页**。

| 公司 | 代码 |
|---|---|
| 太极股份 | 002368 |
| 海康威视 | 002415 |
| 国睿科技 | 600562 |
| 四创电子 | 600990 |
| 萤石网络 | 688475 |

选这 5 家的理由：**同一实控人**，有真实的三层控股链与逐年关联交易。
换成互不相干的公司，多跳题一条都做不出来。

---

## 主要模块

| 模块 | 作用 | 这一层的考点 |
|---|---|---|
| `knowledge/parse.py` | PyMuPDF 文字层 + pdfplumber 表格层 | 每个块必须带页码与章节路径，否则引用无法核验 |
| `knowledge/chunk.py` | 表格独立成块 + 按行分段 + 数字修复 | 截断 872 → 0 块、拆断数字 394 → 0 处 |
| `knowledge/index.py` | FAISS 内积索引 + BM25 | 向量已 L2 归一化，内积即余弦 |
| `knowledge/retrieve.py` | 向量 / BM25 / RRF + 元数据前置过滤 + 查询改写 | 改写让单题目标页从 top-10 外进到第 4 名 |
| `knowledge/pipeline.py` | 检索的「可观测版」：把每一步中间结果摊开 + 拼注入文本 | 教学演示用，生产路径不受影响 |
| `knowledge/extract_graph.py` | 规则抽控股链 / 名单 / 关联交易 | 26 节点 / 110 边，规则抽取 96% |
| `knowledge/graph_query.py` | 内存图查询 + Cypher 导出 | 不依赖 Neo4j 服务也能跑 |
| `eval/rag_eval.py` | 检索层 + 生成层 + 2×2 归因 | 两层分开打分，才知道该改哪一层 |
| `eval/graph_eval.py` | 图题四类判定（答案 / 路径 / 否证） | 判定语义必须分 all / any |

---

## Agent 工具只有两个

这一讲把工具集收敛到知识层的两个能力，注意力回到「两类问题两种索引」：

| 工具 | 覆盖的问题 | 明确「不用于」 |
|---|---|---|
| `search_report` | 单点事实：某个数、某个指标、某句表述 | 多跳 / 聚合 / 按年比对 / 否证 → 用 `query_graph` |
| `query_graph` | 多跳 / 聚合 / 时序 / **否证** | 找单个数字 → 用 `search_report` |

`query_graph` 用 `op` 枚举（`chain` / `listed` / `related` / `exists`）而不是拆成四个工具：
它们共享同一张图，差别只在「怎么走」，所以把「选工具」降级成「选参数」。

> 工具描述是**给模型看的路由信号**，不是给老师看的说明。每个描述都点名了
> 「什么时候别用我、去用另一个」——这一句比任何能力描述都值钱。

---

## 演示界面：RAG 检索过程观察台

```powershell
uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

**启动会先预热**：`Retriever` 初始化只读 FAISS 与 BM25，embedding 模型是懒加载的
（第一次 encode 才加载权重，实测 100 秒级），jieba 分词器也要首次调用才建前缀词典。
所以启动流程会真跑一次完整检索，预热约 90–130 秒，之后每次查询约 0.7 秒。
页面顶部有「已就绪 · 预热 Ns」徽标，等它变绿再操作。

四个页签：

| 页签 | 看什么 | 接口 |
|---|---|---|
| ① 检索与生成 | 改写 → 过滤 → 编码 → 两路召回 → RRF → 拼上下文 → 注入文本 → 生成回答 | `/retrieve`、`/ask` |
| ② 图谱查询 | 自然语言直接提问 → 路由依据 → 等价 Cypher → 结构化边 → 总结 | `/graph` |
| ③ Agent 选工具 | 只给 2 个工具，流式看模型把哪类问题交给谁（Thought / 参数 / 输出） | `/agent` |
| 说明 | 整个项目的文件地图 + 两个指标的口径 | — |

其它接口：`/health`（就绪状态与预热耗时）、`/meta`（语料范围、示例问题、工具清单）。

界面是单文件、无外部 CDN、离线可用；每个页签都标了「这一页对应的代码文件」。
第 ① 页的第 8 步「生成回答」默认不自动跑——前 7 步是本地计算（0.7 秒、零成本），
只有这一步会花一次 API 调用。

---

## 图数据库（可选）：单独演示 Neo4j 时用

**演示页面本身不连 Neo4j**，图查询走内存图（`knowledge/graph_query.py`），
所以不起 Neo4j 也能跑完全部功能。下面这套命令是给「想单独演示图数据库」用的。

先设两个路径变量（按你机器实际安装位置改）：

```powershell
$NEO4J = 'D:\neo4j-community-5.26.0'
$JDK   = 'D:\jdk-17'
$env:JAVA_HOME = $JDK; $env:PATH = "$JDK\bin;" + $env:PATH
```

```powershell
# ① 启动（免安装版用 console；neo4j.bat start 需要先装 Windows 服务）
.\tools\start_neo4j.ps1               # 或 -Background 后台
& "$NEO4J\bin\neo4j.bat" console      # 等价的手动写法

# ② 注入图数据（重新抽边 → 导出 Cypher → 导入，一条命令走完）
.\tools\load_graph.ps1

# ③ 核对（应为 26 节点 / 110 边）
$cs = "$NEO4J\bin\cypher-shell.bat"
& $cs -u neo4j -p neo4j2026 "MATCH (n) RETURN count(n) AS nodes;"
& $cs -u neo4j -p neo4j2026 "MATCH ()-[r]->() RETURN count(r) AS edges;"

# ④ 打开 Browser，用 neo4j / neo4j2026 登录
#    http://localhost:7474

# ⑤ 停止
& "$NEO4J\bin\neo4j.bat" stop
```

> **改过抽取逻辑后重导，必须先清空**：边是用 `MERGE` 写的，不会覆盖已有属性，
> 直接重导会得到「新旧属性混在一起」的库。
> ```powershell
> & $cs -u neo4j -p neo4j2026 "MATCH (n) DETACH DELETE n;"
> & $cs -u neo4j -p neo4j2026 -f "data\cetc\graph\graph.cypher"
> ```

页面上的「等价的 Cypher」是模板拼出来的字符串，**不执行**；复制到 Browser 里跑才是真执行。
两条路必须给出一致结果——这一步抓到过属性名写错（`amount` vs `amount_yuan`）。
完整说明、四类查询的 Cypher、JDK 版本对照见 [`knowledge/NEO4J_SETUP.md`](knowledge/NEO4J_SETUP.md)。

---

## 本次实测数字（都可用上面的命令复现）

| 项 | 数值 |
|---|---|
| 语料 | 15 份 / 3,525 页 |
| 解析 | 26,533 块 / 5,972 表格块；OCR 分支命中 1 页（见「已知限制」） |
| 缺表 | 495 页含财报关键词，195 页缺表（**39.4%**） |
| 分块 | **10,997 块**，表格块 6,616（**60%**） |
| 检索（20 题：14 检索 + 6 拒答） | 向量 Hit@5 **71%** / Ev@5 **93%**；BM25 50% / 79%；混合 57% / 93% |
| 生成 | 答案准确率 向量 **93%** / 混合 **93%** / BM25 79%；溯源率 100%，拒答 100% |
| 归因 | 「靠记忆蒙对」向量 3 / BM25 4 / 混合 5 |
| 索引基准（11k × 1024） | Flat 8.12 ms / IVF 0.57 ms（93%）/ HNSW 0.42 ms（100%）/ PQ 1.75 ms（**65%**，1.7 MB） |
| 端到端延迟 | 混合检索 328 ms，其中**编码 277 ms（84%）**；图查询 0.22 ms |
| 图谱 | 26 节点 / **110 边**（规则抽取 106 = 96%，人工核对 4）；带页码 52（47%） |
| 图题 | **10/10**，同样 10 题交给向量检索 **3/10** |
| RAGAS（3 题，仅口径对照） | Faithfulness 55.6% vs 我们溯源率 100%——判的对象不同，不是谁错 |

---

## 目录

```
code/
├── main.py                     # 命令行入口（三种工具接法 + 离线开关）
├── requirements.txt
├── README.md / ARCHITECTURE.md / USAGE_GUIDE.md / RESUME_GUIDE.md
├── common/
│   └── llm_client.py           # 统一 OpenAI 兼容客户端，配置全走环境变量
├── tools/
│   ├── registry.py             # 工具注册表（本周只暴露 2 个）
│   ├── rag.py                  # search_report：检索包装
│   ├── kg.py                   # query_graph：图谱查询 + 自然语言路由 + Cypher 模板
│   ├── download_reports.py     # 下载年报 PDF
│   ├── probe_pages.py          # 关键词 → 页码反查（标 gold 用）
│   ├── gen_gold_pages.py       # 按数值机械生成 gold 页
│   ├── start_neo4j.ps1         # 可选：启动 Neo4j
│   ├── load_graph.ps1          # 可选：抽边 → 导出 → 导入 Neo4j
│   └── market.py / news.py / messages.py / mock_store.py
│                               # 上一讲工具集，已下线，仅作参考（文件头有标注）
├── harness/react.py            # ReAct 主循环
├── modes/function_call/        # 把 schema 交给模型、把 tool_call 转成函数调用
├── knowledge/                  # ★ 本周主体
│   ├── parse.py                # PDF → 块（带页码与章节路径）
│   ├── chunk.py                # 块 → chunk（表格独立 + 按行分段 + 数字修复）
│   ├── index.py                # FAISS + BM25
│   ├── retrieve.py             # 检索 / 融合 / 过滤 / 改写
│   ├── pipeline.py             # 检索过程的可观测版 + 注入文本组装
│   ├── local_embedding.py      # 本地 embedding（查询侧加指令，文档侧不加）
│   ├── extract_graph.py        # 规则抽图
│   ├── graph_query.py          # 内存图查询 + Cypher 导出
│   ├── bench_index.py          # 四种索引基准
│   ├── bench_chroma.py         # Chroma 嵌入式基准
│   └── NEO4J_SETUP.md          # 可选：Neo4j 启动与导入命令
├── service/                    # FastAPI + SSE + 单文件前端
├── eval/
│   ├── rag_eval.py             # 检索层 + 生成层 + 2×2 归因
│   ├── graph_eval.py           # 图题四类判定 + 向量对照
│   ├── ragas_compare.py        # RAGAS 四项指标对照
│   ├── bench_latency.py        # 端到端延迟拆解
│   ├── questions_rag.json      # 20 题（14 检索 + 6 拒答）
│   ├── questions_graph.json    # 10 题（A/B/C/D 四类）
│   └── *.md                    # 评测与表格处理的设计说明
├── data/cetc/
│   ├── manifest.json           # 语料清单
│   ├── raw_pdf/                # 15 份原始 PDF（94 MB）
│   ├── parsed/                 # 解析产物（26,533 块）
│   ├── chunks/                 # 分块结果（10,997 块）
│   ├── graph/                  # nodes.jsonl / edges.jsonl / graph.cypher
│   └── index_qwen3/            # 索引（已建好，约 84 MB）
└── outputs/                    # 评测结果与基准数据（可重跑生成）
```

---

## 已知限制

- **索引与解析产物都已就绪**，拿到包直接能跑检索与评测；四步链路（parse → chunk → index → eval）
  都可以单独重跑，`parse.py` 单份约 2–3.5 分钟、15 份约 40 分钟。
- **OCR 分支命中 1 页**（海康 2023 封面：文字极少且有图），本机未装 `pytesseract`，
  于是产出了一个占位块（`[扫描页，OCR 不可用…]`）。它被并进了该页的正文块，不影响检索，
  但严格说索引里有 1 处这种提示文本。装上 tesseract 后重跑解析可消除。
- **表格块占 60%**（6,616 / 10,997），markdown 竖线占表格字符 15.9%，都是结构开销。
- **精排（reranker）只实现了代码，没有做过实验。** `knowledge/retrieve.py` 里 CrossEncoder 的调用、
  降级、`eval/rag_eval.py --rerank` 开关都是通的，但 `bge-reranker-base` 没下载，
  所以**从未真正启用过**：所有评测产物的 `"rerank"` 字段都是 `false`，文档里也没有任何
  「加了精排涨多少」的数字。另外四处没接：`pipeline.py`（演示页第 ① 页）、`service/app.py`、
  `tools/rag.py`（`search_report` 工具）、`retrieve.py` 的命令行参数。要补这次实验，
  先下模型，再用同一批题与同一套 gold 开/关各跑一次（口径见 `eval/RAG_EVAL_DESIGN.md`）。
- **免费数据源与本地模型都会变**：换 embedding 模型要重建索引，任何相似度阈值都要重新标定。
- **数字随重跑会小幅漂移**（已观测到索引基准有 ±15% 波动）：写进文档的数字以当次产物为准。
- **RAGAS 每次跑分数会漂**、要联网、要花钱，只适合阶段性体检，不要挂进回归。
- **上一讲那套 agent 级评测（32 条用例）已不在本包内**：它依赖的 `agent_eval/` 与 `judge/`
  属于上一讲的工具集（行情 / 新闻），随工具下线一并移除了。知识层自己的评测是
  `eval/rag_eval.py` 与 `eval/graph_eval.py`，两者都只依赖本包的代码与数据。
