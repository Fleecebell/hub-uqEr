# 联网 RAG 修改说明与逐步验证

## 1. 这次改了什么

原课堂入口读取已经准备好的 `data/cetc/` 年报、向量索引和关系图。新增的 `--mode online` 会根据问题、公司代码和报告年度，从互联网取证，再用本次成功下载和解析的同一批年报建立文本索引与关系图。单独选择 `web` 时，直接查询网页搜索 API。选择年报路线时，也会取网页结果作为补充证据。

```text
问题、股票代码、报告年度
   ├─ 博查 / Tavily ─→ 网页标题、链接、摘要
   └─ 巨潮公告查询，必要时用搜索 API 补找官方 PDF
                  ↓
         下载 PDF → 文字、表格、页码 → 分块
                  ├─ 远程 Embedding → FAISS + BM25 → 文本证据
                  └─ 按年抽取关系 → 节点和边 → 图谱证据
                                      ↓
                 给证据编号、附链接与页码 → 可选模型生成
```

| 文件                                                         | 本次改动及可观察结果                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| [`main.py`](main.py)                                         | 增加 `--mode online`，以及 `--route`、`--codes`、`--years`、`--graph-op`、`--evidence-only`。`--json` 打印结构化结果。 |
| [`tools/web_search.py`](tools/web_search.py)                 | 新增博查和 Tavily 适配层。把不同响应里的标题、URL、摘要和日期归一化。`WEB_SEARCH_PROVIDER` 选择供应商。 |
| [`tools/online_reports.py`](tools/online_reports.py) 与 [`tools/download_corpus.py`](tools/download_corpus.py) | 用股票代码和报告年度查巨潮公告，网页搜索可补找已支持的官方 PDF。下载检查域名、重定向、文件头和大小。巨潮查询使用 HTTPS，并按披露时间优先选符合条件的报告。 |
| [`knowledge/online_rag.py`](knowledge/online_rag.py)         | 串起路由、搜索、年报下载、解析、分块、双索引、证据编号和可选生成。解析使用已有的 `knowledge/parse.py` 和 `knowledge/chunk.py`。未找到或未解析成功的年报放进 `missing_reports`。 |
| [`common/remote_embedding.py`](common/remote_embedding.py)   | 新增 OpenAI 兼容的向量客户端。文档按批向量化，查询用相同的向量模型。按 API 返回的索引恢复批次顺序，向量归一化后交给 FAISS。 |
| [`knowledge/index.py`](knowledge/index.py) 与 [`knowledge/retrieve.py`](knowledge/retrieve.py) | 建索引和查询支持注入远程向量客户端，沿用原来的 FAISS/BM25、过滤与融合实现。联网结果附带 `source_url`，引用可以回到原 PDF。 |
| [`knowledge/extract_graph.py`](knowledge/extract_graph.py) 与 [`knowledge/graph_query.py`](knowledge/graph_query.py) | 抽出可复用的 `build_graph()`。联网模式从本次年报按规则抽边，补上来源链接、报告年和可定位的 PDF 页码。追控股链支持限定年份。 |
| [`service/online_app.py`](service/online_app.py) 与 [`service/static/online.html`](service/static/online.html) | 新增独立 FastAPI 工作台。浏览器与 CLI 共用 `ask_online()`。页面可选查询路线，查看年报覆盖范围、缺失报告、引用和证据。 |
| [`requirements-online.txt`](requirements-online.txt)         | 联网入口的依赖清单。Embedding 在远端执行，安装这份依赖无需准备课堂用的本地向量模型。 |

文字索引负责**从年报里找段落和数字**。图谱负责**查询已经抽取的结构化关系**。从图里查不到边时，当前系统只能报告已查询范围内的证据缺口。图谱覆盖课程的控制、关联交易规则，以及太极股份年报披露的中国电科名单。

### 双索引实际保存什么

```text
data/online/<快照ID>/
  raw_pdf/                 本次下载的官方报告
  parsed/                  解析块、PDF 页码、表格、报告元数据
  snapshot.json            成功纳入索引的报告清单及块数、节点数、边数
  text/
    chunks.json            文本块及公司、年份、页码、原 PDF 链接
    faiss.bin              文本向量索引
    bm25.pkl               关键词索引
    embed_meta.json        向量模型、向量维度和条数
  graph/
    nodes.jsonl            图节点
    edges.jsonl            图关系及报告年、出处、抽取证据
```

快照 ID 由报告清单及其版本信息、Embedding 接口地址、模型名和索引版本决定。命中缓存时可以直接读已有索引。再次提问仍会发起当前路线需要的网络查询，缓存验证主要看**是否避免重复下载和完整文档向量化**。

## 2. PyCharm 中准备环境

在 PyCharm 选择你项目的 Python 解释器，打开 PowerShell 终端。环境变量设置在运行命令的那个终端。

```powershell
cd 'F:\ML\codex\RAG与图谱\code'
python -c "import sys; print(sys.executable)"
python -m pip install -r requirements-online.txt
python -B verify_online.py env
```

`env` 会显示解释器路径、依赖版本和各个 Key 是否配置。它不打印 Key 内容，也不验证账号权限。下面各步若显示 `[PASS]` 且 `$LASTEXITCODE` 为 `0`，说明该步通过。

### 配置真实服务

先用模拟验证检查项目，再按需要填真实配置。

```powershell
$env:WEB_SEARCH_PROVIDER = "bocha"
$env:BOCHA_API_KEY = "你的博查 Key"

# 默认的向量接口为 OpenAI 兼容接口，默认模型 text-embedding-3-small
$env:EMBEDDING_API_KEY = "你的 Embedding Key"

# 使用项目默认的生成模型服务时，填该服务的 Key
$env:LLM_API_KEY = "你的生成模型 Key"
# 使用其他生成服务时，另外配置 LLM_BASE_URL 和 LLM_MODEL。
```

可以在同一终端切换为 Tavily。

```powershell
$env:WEB_SEARCH_PROVIDER = "tavily"
$env:TAVILY_API_KEY = "你的 Tavily Key"
```

用其他兼容向量服务时，按服务商配置 `EMBEDDING_BASE_URL` 和 `EMBEDDING_MODEL`。例如百炼 `text-embedding-v4` 的配置示例和批大小在项目 README。向量 Key 和生成模型 Key 对应各自配置的服务。

## 3. 每一步的验证代码与预期结果

完整代码在 [`verify_online.py`](verify_online.py)。直接运行下面的命令即可。默认使用模拟响应和随包真实年报，报告、解析产物及索引落在临时目录。`--live` 表示该步骤会真实联网；搜索、Embedding 和生成可能计入 API 用量。

### 第 1 步　验证博查和 Tavily 搜索

```powershell
python -B verify_online.py search
python -B verify_online.py search --live
```

第一条会分别给博查和 Tavily 注入样例响应，检查摘要字段被转换成统一的 `text`、`url`、`title`、`published_at`，并确认限制域名的参数发给了对应供应商。第二条使用当前配置的搜索 Key，打印真实结果的标题和 URL。若要实测另一家，切换环境变量后重跑第二条。

### 第 2 步　验证官方年报的定位与下载

```powershell
python -B verify_online.py download
python -B verify_online.py download --live
```

第一条模拟巨潮未返回公告、网页搜索找到多个 PDF 的场景，检查只选官方域名并转为 HTTPS。随后从项目已有样本复制 PDF，核对 `%PDF-` 文件头。第二条实际查 `688475` 的 **2024 报告年度**，打印下载字节数和官方链接。巨潮直接命中时可仅凭公网访问运行这一步。只有需要搜索补找时，才要求搜索 Key。

### 第 3 步　验证解析和分块

```powershell
python -B verify_online.py parse
# 可选，从公网重新下载源报告再解析
python -B verify_online.py parse --live
```

看输出里的解析块数、表格数和检索块数。脚本会验证抽到了表格、分块保留了公司和 2024 年元数据、页码是正整数，并检查有块同时包含“营业收入”和 `544,193.99`（万元写法）。这里读的是年报原文。

### 第 4 步　验证远程 Embedding 接口

```powershell
python -B verify_online.py embedding
python -B verify_online.py embedding --live
```

第一条模拟乱序返回及多批请求，验证向量接口的维度和归一化。第二条只向配置好的服务发送少量测试文本，先确认向量 Key、地址、模型名和批配置能工作，再用整份年报建索引。期望看到文档 `(2, D)` 和查询 `(1, D)`，两边的 `D` 相同，L2 范数为 1。`D` 随服务和模型配置变化。

### 第 5 步　验证同一批年报确实生成两套索引

```powershell
python -B verify_online.py indexes
```

脚本将萤石网络、海康威视的 2024 年报告放入同一次构建，使用测试向量建立真实 FAISS 和 BM25 文件，同时从解析结果抽实际图谱。它会检查 `snapshot.json`、两个文本索引文件、文本块和图的节点边文件，并确认文本块和图谱边的链接都指向快照里的年报。

### 第 6 步　验证两条检索路线

```powershell
python -B verify_online.py text
python -B verify_online.py graph
```

- `text` 用“萤石网络 2024 年营业收入是多少”做混合检索，检查公司、年份过滤以及 PDF 页码引用。再用已知的营收金额做 BM25 回查，检查前五块包含指标“营业收入”和 `544,193.99` 万元这一写法。测试向量用来验证接线，真实召回表现可用第 4 节的命令观察。
- `graph` 查 2024 年萤石网络向海康威视销售商品。检查关系为 `RELATED_SALE`，金额为 `825,092,181.63` 元，出处是萤石网络 2024 年报 **PDF 第 113 页**。脚本也检查限定 2024 年的链路不会拼入其他年度的边。

### 第 7 步　验证缓存

```powershell
python -B verify_online.py cache
```

对同一个报告清单调用两次建库函数，检查两次快照 ID 和清单相同。模拟下载接口总共只被调用两次，每份报告一次。第二次建库也不会重新向量化文档。这条验证专门针对快照复用。

### 第 8 步　验证生成及完整链路

```powershell
python -B verify_online.py entry
python -B verify_online.py flow

# 配置 Key 后，单独测试生成服务
python -B verify_online.py generation --live

# 三类 Key 都可用后，再进行真实端到端测试
python -B verify_online.py flow --live
```

- `entry` 检查 `main.py --mode online` 参数能传入流程，`--json` 输出可解析，且工作台首页文件存在。
- `flow` 让一次问题同时走网页、年报文本、图谱。检查传给生成模型的证据含官方链接、PDF 页码和图谱金额。还会重复用 `evidence_only` 跑一次，检查只取证据时跳过生成。
- `generation --live` 给生成模型一条很短的样例，检查回答含金额 `12` 和引用 `[1]`，验证生成 Key、模型路由和回复格式。
- `flow --live` 从临时空缓存起步，真实查询网页、下载两份报告、调用远程 Embedding、构建索引并生成答案。首次运行耗时与 PDF 大小、解析和接口延迟有关，也会消耗 API 用量。脚本检查三类证据、交易金额和引用编号。

### 一次跑完模拟验证

```powershell
python -B verify_online.py all
$LASTEXITCODE
```

顺序完成环境、搜索、下载样本、解析、向量、双索引、文本、图谱、缓存及入口检查，再验证完整模拟流程。`all` 使用测试向量，不需要付费 API Key。想了解某一步调用了什么函数，可打开 [`verify_online.py`](verify_online.py) 查看同名函数。

## 4. 用实际 CLI 和网页对照验收

配置好搜索和向量 Key 后，先查证据。`--codes` 与 `--years` 明确写出，可以控制实际下载范围。

```powershell
python -B main.py '萤石网络 2024 年的营业收入是多少？' --mode online --route text --codes 688475 --years 2024 --evidence-only
python -B main.py '萤石网络 2024 年向海康威视销售商品的金额是多少？' --mode online --route graph --graph-op related --codes 688475 002415 --years 2024 --evidence-only
```

加 `--json` 可以从实际 CLI 结果直接打开生产快照。用 `both` 让这一次回答同时带两类年报证据。下面代码把结果放进 PowerShell 对象，检查对应文件。

```powershell
$result = python -B main.py '萤石网络 2024 年营业收入及向海康威视销售商品的金额是多少？' --mode online --route both --graph-op related --codes 688475 002415 --years 2024 --evidence-only --json | ConvertFrom-Json
if (-not $result.snapshot) { throw ($result.warnings -join '；') }
$result.snapshot | Select-Object id, chunks, nodes, edges
$result.snapshot.reports | Select-Object stock_code, company_name, year, source_url
$result.missing_reports
$result.warnings
$result.evidence | Select-Object id, kind, page, url
$snapshotPath = Join-Path 'data/online' $result.snapshot.id
Get-ChildItem (Join-Path $snapshotPath 'text')
Get-ChildItem (Join-Path $snapshotPath 'graph')
```

去掉 `--evidence-only` 并配置生成 Key，可检查回答引用中的 `[编号]` 是否对应到 `evidence` 中相同的 `id`。`snapshot` 是报告覆盖范围，`hits` 是文本召回，`graph` 是结构化查询结果，`web` 是搜索结果。遇到答案少一部分，优先看 `missing_reports` 和 `warnings`。

### 验证 FastAPI 接口

在已经设置环境变量的终端启动服务，然后在第二个终端发送请求。第二个终端只负责请求本机服务。

```powershell
python -B -m uvicorn service.online_app:app --host 127.0.0.1 --port 8000
```

打开 [工作台首页](http://127.0.0.1:8000) 看界面，也可以在第二个终端运行以下命令。

```powershell
$body = @{
  question = '萤石网络最近披露了哪些公告？'
  mode = 'web'
  evidence_only = $true
} | ConvertTo-Json
$response = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/ask' -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$response | Select-Object mode, provider, warnings
$response.evidence | Select-Object id, kind, title, url
```

`mode` 应是 `web`，`provider` 是服务器终端配置的供应商。有有效摘要时 `evidence` 里出现 `kind=web`。`evidence_only` 开启时 `answer` 留空。想从网页验证两套索引，选择“文本和图谱”，填 `688475 002415` 和 `2024`，再展开引用查看原文。

## 5. 字段异常时查哪里

| 症状                                        | 先查什么                                                     |
| ------------------------------------------- | ------------------------------------------------------------ |
| `ModuleNotFoundError`                       | 比较 `python -c` 打印的解释器与 PyCharm 项目解释器。用同一个 `python -m pip` 安装依赖。 |
| `BOCHA_API_KEY` 或 `TAVILY_API_KEY` 缺失    | 在实际启动脚本或 Uvicorn 的终端设置 `WEB_SEARCH_PROVIDER` 和所选供应商 Key。先跑 `search --live`。 |
| 搜索成功但年报为空                          | 看 `missing_reports`；用报告年度、股票代码缩小范围。单独跑 `download --live` 确认巨潮或官方 PDF 能访问。 |
| 找到年报但没有索引                          | 先跑 `parse` 和 `embedding --live`。解析通过后重点核对向量 Key、Base URL、模型和服务允许的批大小。 |
| 已有索引但数字没出现                        | 看 `hits` 的年份、公司、PDF 页码和原文。确认正确值在召回片段里，再查生成。 |
| `graph.status = unresolved` / `no_evidence` | 前者检查问题里是否说清关系两端公司和图谱类型；后者检查报告年与范围、相应页是否抽到了关系。 |
| 有证据但 `answer` 为空                      | 检查是否勾选了只看证据，再看生成失败提示，单独跑 `generation --live`。 |
