# Week 10 作业：给 Agent 加上联网搜索能力

> 在课堂 `code` 交付包基础上做最小改动：新增联网搜索与网页正文读取两个工具，
> 保留课堂的本地年报图谱（`query_graph`）作为"其他能力"，其余循环逻辑零改动。
>
> 环境：Windows 11 + Anaconda `py312`（Python 3.12.15），模型走 `LLM_API_KEY` + 默认
> `https://api.deepseek.com` / `deepseek-v4-flash`。全部指标为本机实测，日期 2026-12-17。

------

## 一、改了什么

| 文件                            | 改动                    | 说明                                                         |
| ------------------------------- | ----------------------- | ------------------------------------------------------------ |
| `tools/web_search.py`           | **新增**                | 解析 `cn.bing.com` 搜索结果页，**零 API Key**；返回标题 + URL + 摘要，最多 10 条 |
| `tools/fetch_page.py`           | **新增**                | 给一个 URL，返回该页正文（纯文本，默认前 4000 字，上限 12000） |
| `tools/registry.py`             | 4 处                    | 注册两个新工具（`TOOL_IMPLS` + `TOOL_SPECS` 各加两条）；摘除 `search_report`（本机缺 `faiss` 与本地 embedding 模型） |
| `harness/react.py`              | `SYSTEM_PROMPT` 补 3 条 | ①检索预算 3 次；②要具体事实必须先 `fetch_page` 读正文；③结论带 URL、镜像站不算官方源 |
| `modes/function_call/runner.py` | 删 5 处                 | 该文件向 `run_agent` 传 `history/context/memory_block/skills_index`，本包 `react.py` 不接受，直接 `TypeError` |
| `main.py`                       | 加 `--out`              | 轨迹 JSON 由 Python 按 UTF-8 写盘，绕过 shell 重定向（Windows PowerShell 5.1 的 `>` 会写 UTF-16） |

没有改动的：`harness/react.py` 的循环本体、`common/`、`knowledge/`、`eval/`、`service/`、
课堂原 `README.md`。**循环逻辑与工具接入方式无关**，这条课上结论在本作业里被复用了一次。

### 1.1 仓库里没有的文件（有意排除，非遗漏）

| 目录 | 文件数 | 体积 | 原因 |
|---|---|---|---|
| `code/data/cetc/` | 41 | 221.9 MB | 课堂随包数据（15 份年报 PDF + 预建 Qwen3 索引 + chunks + 图谱），属课程资料而非本作业产出；且 `index_qwen3/faiss.bin` 43.0 MB、`bm25.pkl` 26.4 MB，均超过 GitHub 网页上传的单文件 25 MB 上限，无法用网页方式上传 |
| `code/__pycache__/` | 18 | — | Python 自动生成的字节码，由 `.gitignore` 排除 |

账目：课堂原包 117 个文件（76 代码 + 41 数据）→ 本仓库 80 个文件（76 代码 + 4 新增）。
代码部分逐文件对照原包**无缺失**，新增的 4 个是 `tools/web_search.py`、`tools/fetch_page.py`
与两条轨迹 JSON。复现前需从课堂交付包取得或重建 `code/data/cetc/`；缺少它时 `query_graph`
会报找不到图谱文件，而 `web_search` / `fetch_page` 不依赖它，可单独使用。

------

## 二、工具设计

### 2.1 三个工具的分工（description 里互相点名）

| 工具          | 回答什么                                             | 明确"别用我"                                             |
| ------------- | ---------------------------------------------------- | -------------------------------------------------------- |
| `web_search`  | 不知道去哪找时，定位候选页面（标题 + URL + 摘要）    | 控股关系/集团成员 → `query_graph`；要原文 → `fetch_page` |
| `fetch_page`  | 已有一个 URL，读它的正文                             | 还不知道去哪页 → `web_search`；本工具不会搜索            |
| `query_graph` | 控股链、集团上市公司名单、关联交易、否证（课堂原有） | 单个数字、外部资讯 → 用搜索类工具                        |

工具数是路由精度的直接成本，所以只加两个；"选工具"的问题被降级成"选场景"。

### 2.2 四条设计取舍

1. **复用而非重写**：两个新工具都走 `tools/http_utils.request` 与 `tools/messages`，
   直接继承课堂的超时 5 s / 重试 2 次 / 失败归一（`timeout`、`exec_error`）与"错误三要素"文案
   （`ok_block` / `empty_block` / `fail_block` / `param_block`）。新增代码只有解析与裁剪。
2. **返回值必须有预算**：搜索只给 5×(标题 + URL + 120 字摘要)；正文只给前 4000 字，
   并在末尾标注"已截断：本页正文共 N 字，这里只给了前 4000 字"。这个标注不是装饰——
   实测模型正是据此在回答里主动声明"概念段未落在抓取范围内"。
3. **搜 ≠ 读**：搜索只返回摘要，而摘要通常不含答案所需的数字或原文表述。
   提示词第 8 条把"先搜 → 再读 → 后答"写成硬规则，不留给模型自由发挥。
4. **失败要分型，不能只报"失败"**：参数错给正确示例（`param_block`）；接口坏给
   `exec_error` + 下一步建议；页面读不到给 `empty` 并说明"JS 渲染 / 反爬"两种可能，
   同时要求模型退回摘要层并如实说明。三种情况都不允许编造。

### 2.3 关键代码位置

| 逻辑                                                         | 位置                                                      |
| ------------------------------------------------------------ | --------------------------------------------------------- |
| 结果页解析（`class="b_algo"` 块 → 标题/URL/摘要）            | `tools/web_search.py` 顶部三条正则 + `web_search()`       |
| 正文提取（先删 `script/style/nav/footer`，再取 `<p>` 段落，不足 200 字退回整页） | `tools/fetch_page.py` 的 `_DROP` / `_P` 与 `fetch_page()` |
| 编码兜底（检出乱码后按 `<meta charset>` 重取一次）           | `tools/fetch_page.py` 的 `_get()`                         |
| 工具注册（schema 与实现分离）                                | `tools/registry.py` 的 `TOOL_SPECS` / `TOOL_IMPLS`        |
| 检索预算与"先读后答"约束                                     | `harness/react.py` 的 `SYSTEM_PROMPT` 第 7–9 条           |

------

## 三、验证结果（本机实测）

### 3.1 工具单测（不走模型）

| 检查                                     | 结果                                                         |
| ---------------------------------------- | ------------------------------------------------------------ |
| `web_search('量子计算 最新进展', 3)`     | `ok=True`，208 ms，3 条带 URL 结果                           |
| `fetch_page('https://www.ezviz.com/cn')` | `ok=True`，159 ms，取到官网正文                              |
| 注册表一致性                             | `TOOL_SPECS` 与 `TOOL_IMPLS` 均为 `['query_graph','web_search','fetch_page']` |
| 参数级 description 生效                  | `query` 描述已改为「2–5 个词，不带年份与『对比/排行』」      |

### 3.2 闭环题（搜 → 读）

> "先搜到 CrewAI 的官方文档，再读正文，用两句话说明它怎么定义一个 Crew。"（`--max-steps 5`）

- 工具序列：`web_search → web_search → web_search → fetch_page → fetch_page`
- **5 步 / 失败 0 次 / 13,579 ms**，各步耗时 `[1229, 125, 136, 1163, 2510] ms`
- 关键行为：
  - 用满 3 次搜索预算后主动转去读正文，且读了两次（第一页信息不够）；
  - 答案给出官方 URL `https://docs.crewai.com/en/concepts/crews`；
  - 主动说明"我只取到前 4000 字（共约 1.4 万字），『What is a Crew』的概念段没落在抓取范围内"
    —— 这是 `fetch_page` 的截断标注被模型转述给用户，属于设计生效，不是巧合。

### 3.3 双工具题（本地图谱 + 联网搜索）

> "萤石网络的间接控股股东是谁？顺便查一下它最近的公开报道。"

- 工具序列：`query_graph → web_search → web_search → web_search → fetch_page`
- **5 步 / 失败 0 次 / 12,538 ms / token 5,112 + 1,123**，各步耗时 `[4, 182, 127, 138, 236] ms`
- 答案形态：以表格给出三层控股链，每条边带「年份 + 页码」——
  海康威视 → 萤石网络（2025，第 5 页）、中电海康集团 → 海康威视（2025，第 7 页）、
  中国电子科技集团 → 中电海康集团（**主动标注"年份未标注、页码未定位"**）。
- 两个数据源没有混用：股权链全部来自本地年报图谱，公开报道来自联网搜索。
- 对照参考：`query_graph` 单次 4 ms，`web_search` 单次 127–182 ms，`fetch_page` 1.2–2.5 s
  —— 本地计算与网络抓取差 2–3 个数量级，这也是"能用本地图谱就不用联网"的现实依据。

### 3.4 证据文件

| 文件                                 | 内容                                          |
| ------------------------------------ | --------------------------------------------- |
| `outputs/homework_trace_双工具.json` | 3.3 的完整轨迹（工具参数、观察、耗时、token） |
| `outputs/homework_trace_闭环.json`   | 3.2 的完整轨迹                                |

------

## 四、已知限制（都有实测依据）

1. **必应对品牌词倾向返回官网首页**：搜"海康威视 2025 年三季报"时，10 条里 8 条是官网子域
   （`hikvision.com/cn`、招聘站、合作伙伴站），而官网首页多为 JS 渲染，`fetch_page` 只能拿到
   几十字导航。此时工具按"读不到正文"如实上报（`error_type=empty`），**不允许拿摘要冒充原文**。
2. **`fetch_page` 只取前 N 字，没有 offset**：长文档的后半部分读不到。本次 CrewAI 文档
   约 1.4 万字，概念段在 4000 字之外，因此没读到——模型在答案里如实说明了这一点。
3. **不识别 PDF**：搜索结果里出现 `.pdf` 链接时（如本次的 `caict.ac.cn/...pdf`），
   工具会把二进制当文本处理，目前没有做类型校验，需要人工避开。
4. **段落阈值 15 字会丢掉短段落**：`fetch_page` 只保留长度 > 15 字的 `<p>`，
   页面里较短的说明句会被丢弃，导致拼接后的正文偶有跳句。
5. **步数用满时 token 记为 `{}`**：`react.py` 的 `_forced_summary` 分支不回填 `total_tokens`。
   本作业的闭环题（`--max-steps 5`，正好用满 5 步）就是这种情况：`token {}` 但有正常答案，
   属于统计口径瑕疵，不影响答案质量。
6. **`search_report` 未暴露**：课堂的向量检索工具依赖 `faiss` 与本地 `Qwen3-Embedding-0.6B`，
   本机未安装（实测报 `ModuleNotFoundError: No module named 'faiss'`），故不注册，
   避免模型选中一个必然失败的工具。

------

## 五、踩坑记录（编码链路上每一跳都可能改坏字节）

| 现象                                                         | 根因                                                         | 解法                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| `TypeError: run_agent() got an unexpected keyword argument 'history'` | `runner.py` 按更晚版本传了 4 个记忆/压缩参数，本包 `react.py` 不收 | 删掉调用方的多余参数（不给 `react.py` 加 `**kwargs` 假装支持） |
| `UnicodeEncodeError: 'gbk' codec can't encode character '\u2082'` | 中文 Windows 下 Python stdout 默认 GBK，答案里出现下标字符 `₂` | `$env:PYTHONIOENCODING = "utf-8"`；或在 `main.py` 里 `sys.stdout.reconfigure(encoding="utf-8")` |
| `json.load` 报 `invalid start byte 0xff`                     | Windows PowerShell **5.1** 的 `>` 重定向默认写 UTF-16        | 不靠 shell 存数据                                            |
| `JSONDecodeError: Invalid control character`                 | PowerShell 用 cp936 解码 UTF-8 字节后再拼接                  | 让程序自己写文件：`Path(...).write_text(..., encoding="utf-8")`（即本作业新增的 `--out`） |

结论：**产物由程序按 UTF-8 显式写盘，不经过 shell 重定向。** 编码不显式指定，就一定会在
某个环节出事，而且报错位置往往离真正原因很远。

------

## 六、可继续做的

1. `fetch_page` 支持 `offset`/分页，让模型能读完长文档；
2. `fetch_page` 增加内容类型校验，`.pdf` 直接返回"不支持"而不是输出乱码；
3. `web_search` 加域名黑白名单（过滤镜像站、门户聚合页），减少模型自行判断的成本；
4. 把两个工具接进 `modes/cli` 与 `modes/mcp`（注册表已就绪，只需各补一层包装）；
5. 为两个工具录 `tools/fixtures.json`，断网也能回放（`TOOLS_MOCK=1`）。

------

## 七、复现命令

```powershell
cd <克隆下来的仓库>/week10/code
# 前置：把课堂交付包的 code/data/cetc/ 放到这里（本仓库未含 221.9 MB 数据）
$env:PYTHONIOENCODING = "utf-8"

# 工具单测
python -c "import sys; sys.path.insert(0,'.'); from tools.web_search import web_search; r=web_search('量子计算 最新进展', 3); print(r['ok'], r['latency_ms'], 'ms')"
python -c "import sys; sys.path.insert(0,'.'); from tools.fetch_page import fetch_page; r=fetch_page('https://www.ezviz.com/cn'); print(r['ok'], r['latency_ms'], 'ms')"

# 注册表
python -c "import sys; sys.path.insert(0,'.'); from tools import registry; print([t['function']['name'] for t in registry.get_python_schema()])"

# 两条取证轨迹
python main.py "先搜到 CrewAI 的官方文档，再读正文，用两句话说明它怎么定义一个 Crew。" --max-steps 5 --json --out outputs\homework_trace_闭环.json
python main.py "萤石网络的间接控股股东是谁？顺便查一下它最近的公开报道" --json --out outputs\homework_trace_双工具.json

# 读回统计
python -c "import json;d=json.load(open('outputs/homework_trace_双工具.json',encoding='utf-8'));print(d['step_count'],d['error_count'],d['total_ms'],d['total_tokens'])"
```
