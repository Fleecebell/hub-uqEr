# 用 LangChain 重写第 10 周项目里的 RAG

> 第 10 周课后补充材料（不是作业答案）：课上讲完项目后，有同学想看 LangChain 怎么写，
> 这里把同一个 RAG 换框架实现一遍，方便对照着读。

课上那个投研工作台的 RAG 部分是手写的：faiss + rank_bm25 + 自己写的 RRF + 自己的提示词拼装。
这个包把它用 **LangChain 1.x** 重新实现了一遍，用来回答一个具体问题：

> 换成框架，到底少写了什么？又有什么是框架根本替不了的？

代码完全独立（不从项目里 import 任何东西），数据是从项目复制过来的：
15 份年报切好的 10997 个块，外加一份原始 PDF 用来演示「用 LangChain 从 PDF 开始」那条路。

---

## 先看结论

1. **框架省掉的是机械封装，不是判断。**
   向量库、BM25、RRF 融合、链式调用、提示词模板，这些都有现成件，代码量确实少了一截；
   但「分块怎么切」「元数据放什么」「过滤怎么施加」「分数怎么比」仍然由你决定，
   而且框架在这些地方埋了几个不易发现的默认行为（见下面的坑）。

2. **两个入口没有被替代：文档解析和分块。**
   `PyPDFLoader` 三行就能读出 PDF，`RecursiveCharacterTextSplitter` 三行就能切块，
   但年报一进去，表格被拉平成流水、跨行数字被空格拆断。项目为此自己写了
   pdfplumber 解析 + 保表格的分块逻辑，这两步在本包里也保留为「框架路线的对照」。

3. **三个边界必须自己处理**：
   BM25 没有元数据过滤、`EnsembleRetriever` 不认 top_k、FAISS 的 `filter` 是「先捞再筛」。
   这三处不处理，链路照跑、结果悄悄变差。

4. **分数口径不同，别直接比大小**：
   项目里是余弦相似度（越大越近），LangChain 的 FAISS 默认是 L2 距离（越小越近）。
   向量都归一化过，两者排序完全等价，只是刻度不同。

---

## 目录结构

```
week10_langchain_rag/
├── README.md                     本文件
├── requirements.txt
├── data/                         从项目复制的数据（不改动）
│   ├── chunks_target500.json     10997 个分块，约 16 MB
│   ├── manifest.json             15 份年报的清单（公司、年份、cninfo 链接）
│   └── pdf/600990_2025_四创电子.pdf   一份原始 PDF，演示 LangChain loader 用
├── common/
│   ├── config.py                 路径、模型注册表、本地模型查找、LLM 环境变量
│   ├── embeddings.py             Embeddings 子类：把本地模型接进 LangChain
│   ├── documents.py              两条 Document 来源：已分块的 JSON / PDF 现切
│   ├── retrievers.py             向量 / BM25 / 混合 RRF / 过滤 / 查询改写
│   └── prompts.py                提示词（与项目同一份口径）
├── build_index.py                建 FAISS 索引（唯一的耗时步骤）
├── retrieve_demo.py              三路检索对比（不调用大模型）
├── rag_chain.py                  问答链：LCEL 与 create_retrieval_chain 两种写法
└── outputs/                      建索引的产物（index_<模型名>/）
```

---

## 环境准备

### 1. 依赖

```bash
pip install -r requirements.txt
```

注意 LangChain 1.x 把包拆得很细，`langchain-community`、`langchain-classic`、
`langchain-openai`、`langchain-text-splitters` 都要单独装（`requirements.txt` 里都列了）。

### 2. 本地 embedding 模型（必装，索引和查询都要用）

默认用 `Qwen3-Embedding-0.6B`（1024 维，约 1.2 GB）。程序按这个顺序找模型目录：

1. `--model-dir <目录>`
2. 环境变量 `EMBED_MODEL_ROOT` 指向的根目录下的 `Qwen3-Embedding-0.6B/`
3. 本包内的 `models/Qwen3-Embedding-0.6B/`
4. 逐级向上找 `pretrain_models/Qwen3-Embedding-0.6B`（含「上一层目录下的某个子目录/pretrain_models」）

放在以上任一位置都能自动找到，找不到会直接报错并打印下载命令，不会偷偷联网下载。

想换轻量模型（512 维，约 95 MB）就加 `--model-key bge-small`，**索引要另建一份**。

### 3. 大模型 API（可选）

问答那一步需要 OpenAI 兼容接口。不配也能用：会自动转成 dry-run，只打印提示词、不花钱。

```bash
export LLM_API_KEY=sk-xxx          # 也接受 DEEPSEEK_API_KEY
export LLM_BASE_URL=https://api.deepseek.com   # 换成任意 OpenAI 兼容地址
export LLM_MODEL=deepseek-v4-flash
export LLM_EXTRA_HEADERS=''        # 某些网关要额外请求头的，用 JSON 传
export LLM_DISABLE_THINKING=1      # 关掉推理模型的思考模式，省钱且正文不容易空
```

### 4. 建索引（只需要一次）

```bash
python build_index.py                # 全量 10997 块：GPU 约 8 分钟（实测 478 秒）
python build_index.py --limit 500    # 先跑 500 块验证流程通不通
python build_index.py --device cpu   # 纯 CPU 也能跑，但慢一个数量级，别在课堂现场等
```

产物在 `outputs/index_qwen3/`：`index.faiss`（向量，45 MB）、`index.pkl`（文档仓库，14 MB）、
`index_meta.json`（模型名、维度、条数、耗时——判断「索引和模型对不对得上」就看它）。

**这个索引已经随包提供了一份**（用 Qwen3-Embedding-0.6B 建的，共 59 MB），
所以拿到包可以直接跳到下面的「快速开始」，不必先等八分钟。
只有换了 embedding 模型（比如 `--model-key bge-small`）才需要重建。

---

## 快速开始

```bash
# ① 三路检索对比：同一道题，向量 / BM25 / 混合各捞到什么
python retrieve_demo.py --q "2024年的营业收入是多少" --company 萤石网络 --year 2024 --manual-rrf

# ② 看「实际要发给模型的那段文本」，不调用模型
python rag_chain.py --q "2024年的营业收入是多少" --company 萤石网络 --year 2024 --dry-run --debug

# ③ 真正问答（LCEL 写法）
python rag_chain.py --q "2024年的营业收入是多少" --company 萤石网络 --year 2024

# ④ 换成经典链写法（create_retrieval_chain）
python rag_chain.py --q "2024年的营业收入是多少" --company 萤石网络 --year 2024 --style classic
```

`retrieve_demo.py` 的输出长这样（下面这些数字是实测，页码/分数会随语料变化）：

```
问题：2024年的营业收入是多少
过滤：company=萤石网络  year=2024
改写：'营业收入是多少'（删掉了 ['2024年']）
候选块：661/10997

【vector】5 条，耗时 379 ms
  1. 萤石网络 2024 p145 [三、营业利润（亏损以“－”号填列）] | 三、营业利润 ...
【bm25】5 条，耗时 5 ms
  1. 萤石网络 2024 p136 [三、关键审计事项] | 二、可转换公司债券情况 ...
【hybrid】5 条，耗时 342 ms
  1. 萤石网络 2024 p145 [...] | ...

手写 RRF 融合（c=60，两路等权 0.5/0.5，与 EnsembleRetriever 对照）
  1. score=0.016009  向量#1  BM25#4  | 萤石网络 2024 p145 ...
  一致性检查：一致 ✓
```

三路结果不一样，这本身就是这一层要讲的东西：

- 向量排第一的是「营业利润」那张表（语义上「营业收入」和它几乎挨在一起）；
- BM25 排第一的是审计报告开头（字面重合最多），但它在向量那一路没进候选；
- 混合后的前 5 条，基本都是两路都命中的块（p145 / p233 / p45 / p44）。

最后一条值得注意：**只在单路排第一、另一路没出现，融合后反而会被摊薄**。
RRF 用的是「两路名次之和」，一路缺席就拿不到那半份分。
这也是为什么过滤、改写、分词这些事要两边一致——两路对不上，融合就是在打架。

---

## 代码怎么读（建议顺序）

### 1. `common/documents.py` —— 先定数据

LangChain 里所有东西都围绕 `Document(page_content, metadata)`。这个文件只干一件事：
把材料变成 Document，并且**把 metadata 定好**。

两条路线都留着，因为对照本身是结论：

| 路线 | 代码 | 结果 | 结论 |
|------|------|------|------|
| A 读已分好的块 | `load_chunks_as_documents` | 10997 条，带页码/章节/公司/年份 | 推荐：与手写版分块口径一致，结果可比 |
| B 从 PDF 现切 | `load_pdf_documents` | 一份年报 → 541 条，只有页码 | 表格丢结构、数字被拆断，只适合快速试水 |

### 2. `common/embeddings.py` —— 再定向量

`Embeddings` 抽象类只有两个方法：`embed_documents`（文档侧，批量）和 `embed_query`（查询侧，单条）。
实现它就能接进任何向量库。

这里没有用现成的 `HuggingFaceEmbeddings`，原因写在文件开头：
Qwen3-Embedding / BGE 是**非对称**模型，查询侧要加任务指令、文档侧不加，
现成封装对两侧用同一套编码，指令加不上去；而且维度校验、显存不足降级这些也得自己控制。

文件末尾可以直接跑：`python common/embeddings.py`，会打印三条句子的相似度，
用来确认「模型加载对了、方向没反」。

### 3. `common/retrievers.py` —— 检索层（本包的重头）

三路检索 + 过滤 + 改写都在这里。几个关键点：

- **BM25 必须传中文分词函数**。`BM25Retriever` 默认按空格切词，中文会整个问题变成一个词，
  检出来是空的，而且不报错。用 `preprocess_func=jieba_preprocess`。
- **BM25 没有 metadata filter**。向量库有 `filter=`，BM25 没有；它的做法是
  「先把文档筛成子集，再在子集上建索引」。这也解释了为什么换个过滤条件就要重建一次。
- **`EnsembleRetriever` 不截断**。它返回两路并集（最多 2×recall_k 条），要几条得自己切——
  所以包了一层 `TopKRetriever`。顺便，这个类也演示了「自己实现一个 retriever」有多简单：
  继承 `BaseRetriever`，写一个 `_get_relevant_documents`。
- **RRF 不是黑盒**。`rrf_fuse_manual` 是 20 行的原味实现，用途是和 `EnsembleRetriever`
  的排序做一致性对照（`retrieve_demo.py --manual-rrf` 会打印「一致 ✓ / 不一致 ✗」）。
- **查询改写**框架没有现成件，还是自己写：把已经用于过滤的公司名/年份从问题里删掉，
  否则封面页会挤掉目标页（文件里有实测说明）。

### 4. `build_index.py` —— 建索引

没有用一行 `FAISS.from_documents(...)`，而是自己分批算向量再 `FAISS.from_embeddings(...)`。
两个原因：进度可见（几分钟的任务不能没有输出）、以及说明「向量库只是向量 + 文档的容器」。

### 5. `rag_chain.py` —— 问答链

两种写法：

```python
# LCEL：逐步组装，中间态都能拿到
chain = (
    RunnableLambda(rewrite)                                   # 问题 → 改写
    | RunnablePassthrough.assign(docs=... | retriever)        # 检索
    | RunnablePassthrough.assign(ctx=lambda d: format_docs(d["docs"]))
    | RunnablePassthrough.assign(answer=prompt | llm | StrOutputParser())
)
```

```python
# 经典链：封装好的一体化 RAG
combine = create_stuff_documents_chain(llm, prompt, document_prompt=DOCUMENT_PROMPT)
chain = create_retrieval_chain(retriever, combine)
result = chain.invoke({"input": 问题})   # 拿到 result["answer"] 和 result["context"]
```

两者跑的是同一条链路。LCEL 多写十几行，换来的是「每一步都能插东西、都能打印」；
经典链代码短，但中间态是固定的，想加一步（重排、截断、加字段）就得绕开它。

---

## 手写版 vs LangChain 版：逐环节对照

| 环节 | 手写版（课上项目） | 本包（LangChain） | 差别与结论 |
|------|------------------|------------------|-----------|
| 解析 PDF | pdfplumber，保表格、修断数字 | `PyPDFLoader`（演示）+ 复制项目解析产物 | 框架 loader 对年报表格无能为力，正式用途还是要自己写 |
| 分块 | `knowledge/chunk.py`，表头重复、短块合并、章节路径 | 复制项目分块；另演示 `RecursiveCharacterTextSplitter` | splitter 只能按字符/分隔符切，不懂「表格不能切开」 |
| 向量化 | `knowledge/local_embedding.py` | `common/embeddings.py`（同一个模型、同一套指令前缀） | 非对称编码必须自己实现，**框架不提供** |
| 向量库 | `faiss.IndexFlatIP` + 自己读写文件 | `FAISS` 向量库（内部还是 faiss） | 框架省了序列化、docstore、as_retriever 这些管道 |
| 关键词检索 | `rank_bm25.BM25Okapi` + jieba | `BM25Retriever`（内部还是 rank_bm25） | 等价；中文必须自己传分词函数 |
| 元数据过滤 | `IDSelectorBatch` 前置过滤 | `filter=` 字典（先捞 `fetch_k` 再筛） | 语义都叫过滤，机制不同：前者只在候选里搜，后者多捞一些再筛 |
| 融合 | 自己 20 行 `rrf_fuse` | `EnsembleRetriever`（加权 RRF，`c=60`） | 等价，且能对上（`--manual-rrf` 实测一致） |
| 精排 | 预留 CrossEncoder，缺模型未启用 | 没做 | 本包少了这一路；项目里也没真正跑起来 |
| 提示词 | 字符串模板 + `str.format` | `ChatPromptTemplate` | 模板化之后能校验变量、能组合，但提示词内容还是得自己想 |
| 调用模型 | `openai` SDK + 手写 messages | `ChatOpenAI` + LCEL | 框架接管重试、超时、流式、回调 |
| 输出解析 | 手动取 `resp.choices[0].message.content` | `StrOutputParser` | 一行 |
| 可观测 | 自己写 debug 页，逐步返回中间态 | `--debug` 手写打印 | 框架有 LangSmith/callback，教学场景自己打印更直观 |

一句话：**框架覆盖的是「连接」和「搬运」，覆盖不了「决定」。**

---

## LangChain 1.x 的坑（都是本包实际踩过的）

| 现象 | 原因 | 解法 |
|------|------|------|
| `No module named 'langchain.chains'` / `'langchain.retrievers'` | 1.x 把经典链和 `EnsembleRetriever`、`ContextualCompressionRetriever` 挪到了 `langchain_classic` | 装 `langchain-classic`，改从 `langchain_classic.chains` / `langchain_classic.retrievers` 导入 |
| `No module named 'langchain.text_splitter'` | 文本切分拆成独立包 | 装 `langchain-text-splitters`，`from langchain_text_splitters import ...` |
| `EnsembleRetriever` 返回几十条文档 | 它返回两路并集，不认 `k` | 外面包一层截断（本包用 `TopKRetriever`） |
| BM25 检出来是空的 | 默认按空格切词，中文整句变成一个词 | `preprocess_func` 传 jieba |
| `filter={"year": 2024}` 查不到任何东西 | metadata 里存的是字符串 `"2024"`，等值比较不做类型转换 | 过滤值统一 `str()`；建 Document 时就把 year 定成字符串 |
| `filter=` 之后不足 k 条 | 默认 `fetch_k=20`：先捞 20 条再按元数据筛，某公司某年只占语料一小部分，筛完就空了 | `fetch_k` 调到 200 |
| 加载索引报「需要 allow_dangerous_deserialization」 | 文档仓库是 pickle，反序列化等于执行代码，1.x 默认禁止 | `load_local(..., allow_dangerous_deserialization=True)`，但只加载自己建的索引 |
| 分数看起来「越小越像」 | FAISS 包装默认 L2 距离索引；项目里是内积（余弦） | 归一化向量下排序等价，比排名别比分值；或换算 `cos = 1 - d²/2` |
| 模型答得对但没有页码 | 经典链默认只把正文塞进 `{context}` | `document_prompt` 自定义，把公司/年份/页码带进去 |
| 模型返回空正文 | 推理模型先输出思考 token，`max_tokens` 给小了会被吃光 | `max_tokens` 给足（本包 2048）、或 `LLM_DISABLE_THINKING=1` |
| `create_retrieval_chain` 的输入格式 | 它约定 `{"input": 问题}`，不是字符串 | 传 dict；查询改写在链外先做 |

---

## 数据说明

- `data/chunks_target500.json`：15 份年报（太极股份、海康威视、萤石网络、四创电子、国睿科技，
  2023–2025）切成的 **10997 个块**，中位长度 486 字。这份分块来自课上项目，
  分块规则（表格按行分段并重复表头、短块合并、数字断行修复）都在项目代码里。
- `data/manifest.json`：原始 PDF 的公司、年份、公告编号与 cninfo 下载链接。
- `data/pdf/600990_2025_四创电子.pdf`：一份原始 PDF（约 1.6 MB），只用于演示
  「从 PDF 开始」的路线（`python build_index.py --source pdf`）。

复制而不是 import：项目目录会随每周迭代变化，作业包如果直接依赖它，
换个目录就跑不起来。复制一份数据，代码就自成一体了。

原始 PDF 来自巨潮资讯网（cninfo）公开披露的年报，仅供课程学习使用。

---

## 常见问题

**Q：报「没找到本地 embedding 模型目录」怎么办？**
按报错里列出的路径放一份模型，或设 `EMBED_MODEL_ROOT` 指向模型根目录，或用 `--model-dir` 指定。
模型目录里必须有 `.safetensors`（或 `pytorch_model.bin`）才算数——半下载的空壳目录会被跳过。

**Q：没有 API Key 能跑吗？**
能。`rag_chain.py` 检测不到 Key 会自动转 dry-run，把「本来要发给模型的消息」完整打出来。
调检索、调提示词的时候，这个模式比真调模型有用。

**Q：建索引太慢？**
先 `--limit 500` 跑通流程；全量时用 GPU（`--device cuda`）、`--batch 64`。
纯 CPU 也跑得动，但慢一个数量级，适合睡前挂着跑。

**Q：换了 embedding 模型要做什么？**
重建索引（`--model-key bge-small` 会写到 `outputs/index_bge-small/`，两份索引互不影响）。
维度和相似度分布都变了，任何凭经验写死的阈值都要重新标定。

**Q：想加精排（rerank）？**
`langchain_classic.retrievers.ContextualCompressionRetriever` + 一个 CrossEncoder 打分器即可，
包住本包的 hybrid retriever 就行。项目里设计过这条路、但没有真正启用，本包也没做——
留作练习更好。

---

## 可以顺着做的三个练习

1. **加精排**：`ContextualCompressionRetriever` 包住 hybrid 检索，对比「加/不加」的召回质量。
   （注意容易踩的一脚：子块本身不完整时，精排反而会把对的块挤掉。）
2. **换模型再比一次**：`--model-key bge-small` 重建索引，同样的题看三路排序的变化。
3. **让模型自己抽过滤条件**：现在的公司/年份是命令行传的。
   LangChain 有 `SelfQueryRetriever`（用 LLM 把「萤石 2024 年营收」拆成「查询 + filter」），
   可以拿它替换掉手写的 `rewrite_query`，对比两者哪个更稳。
