# 公告雷达 · 投研公告分析工作台

> 独立新建的 harness，位于 `D:\AI\week11\week11\`。它只参考旧顶层 week11 的功能，**不修改、不 import 旧 week11**。  
> 主题：面向公告、新闻标题与短文本的投研分析；把 week6–10 做过的可用工具有选择地重新封装，配上自写的上下文压缩、长期记忆和网页观察台。

## 快速开始

```powershell
cd D:\AI\week11\week11
$env:LLM_API_KEY = "sk-..."           # 也接受 DEEPSEEK_API_KEY；本机用户环境已有则新开终端会继承
python main.py --serve --port 8765
# 浏览器打开 http://127.0.0.1:8765

# 命令行一次问答
python main.py --ask "请分析这条标题属于什么主题：贵州茅台：2023年年度业绩预告" --max-steps 4

# 离线自测（不用 Key、不联网、不调 LLM）
python tests\selftest.py

# 工具对照小实验（只用本地权重，不调 LLM）
python eval\benchmark_tools.py
```

页面运行时也可直接 `python -m uvicorn service.app:app --host 127.0.0.1 --port 8765`。本会话实际联调使用端口 `8765`。

## 页面功能

页面是单文件离线前端，三栏：

- **左栏**：新对话、示例问题。对话本身是 SSE 实时流。
- **中间**：用户/助手消息；每一步工具调用实时写入右侧“轨迹”。
- **右栏五个页签**（轨迹 / 上下文 / 记忆 / 工具 / 技能）：
  1. **轨迹**：记忆注入条数、每轮 token 组装、工具参数与返回（含耗时、成功/失败）、压缩动作；
  2. **上下文**：总占用/预算百分比、system/tools/memory/history 四块占比、本轮实际消息清单；
  3. **记忆**：SQLite 长期记忆可增、删、查看；新对话仍自动带偏好；
  4. **工具**：12 个 schema 的说明、参数、模型权重状态。

顶栏可改 budget（4000–128000）、压缩策略（`truncate/summary/window/none`）和模型服务状态；配置从下一轮生效。

### API

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/`、`/api/health`、`/api/tools`、`/api/skills` | 页面、健康/OCR/Key/技能数、工具与技能清单 |
| POST/GET | `/api/uploads`、`/api/attachments/{id}`、`/api/attachments/{id}/image` | 上传图片/需求文档/xlsx 模板，取附件元数据/提取文本/原图预览 |
| POST | `/api/sessions`、`/api/sessions/{sid}/config` | 新会话、改预算/策略/最大步数 |
| POST | `/api/sessions/{sid}/turn` | 提问；返回 SSE（`memory/context/tool_start/tool_result/compaction/final/saved/error`） |
| GET | `/api/sessions/{sid}`、`/api/memory` | 会话状态/上次轨迹、记忆与写入日志 |
| POST/DELETE | `/api/memory`、`/api/memory/{id}`、`/api/memory/clear` | 手动增删记忆 |

会话只在服务进程内存在，重启服务会丢当前对话；**长期记忆在 `outputs/memory.db`，重启仍在**。每次完成问答的轨迹写到 `outputs/traces/`。

## 12 个工具

| 工具 | 来源 | 默认/后端 |
|---|---|---|
| `classify_title` | week6 BERT checkpoint | 15 类 → 4 主题、相关性、置信度、`research/review/drop`。阈值默认 0.8 |
| `extract_events` | week7 checkpoint | 默认 `crf`（BERT-CRF）；`linear` 为对照。输出事件类型、触发词、起止、角色论元 |
| `match_text` | week8 | `hybrid` 默认：BiEncoder+BM25 两路召回→RRF→CrossEncoder精排；也可 `cross`、`bi`、`bm25` |
| `calculate` / `percentage` / `convert_unit` | week9 | AST 安全表达式、百分比、长度/质量/温度换算 |
| `search_public_web` | week10 | Tavily/Serper/BoCha/SearXNG 自动选择；无 Key 回退 Bing；结果显示站点/日期/链接 |
| `memory_search` / `memory_write` | 新系统核心 | 只查/写长期记忆；`memory_write` 的 `source` 由运行环境填，不让模型编造 |
| `inspect_testcase_template` | 新系统核心 | 读上传的 `.xlsx` 模板：工作表、表头、下拉选项、已有行数、填写说明 |
| `write_testcase_file` | 新系统核心 | 把模型生成的 cases/coverage 写入模板副本，另存到用户指定的任意目录（省略=default `outputs/testcases`）；不覆盖输入模板/同名文件 |
| `read_attachment_text` | 新系统核心 | 长文档/OCR 文本按 `start/max_chars` 分段读 |

所有工具统一 `{"ok","content","error_type","latency_ms","data"}`；`tools/registry.py::dispatch` 捕获异常并转成模型可读的失败结果。工具 schema 顺序固定，不随后端状态变化。

### 技能：`skills/*.md`（索引常驻、正文按需）

- 注册表 `skills/registry.py` 启动/文件改动时扫描 `skills/*.md`，解析简单 `key: value` frontmatter：`name`（kebab-case）、`description`、`when_to_use`、`triggers`（逗号/中文逗号分隔）、`version`。
- **索引**（含 6 个技能）追加到固定 system，每轮可见；**正文**只有问题的触发词命中时，按命中条数排序附到当轮 user Turn 的末尾（位于 memory 之后），因此旧 system/history 不改、KV 前缀不被破坏。整个技能的 `content_for_model()` 都会把正文固定保存在当轮 Turn 里，同一轮多次工具调用看到完全相同的正文。
- 网页新增 **「技能」页签**：可看索引规模、每个技能的描述/触发词/正文预览；轨迹里每次出现 `✦ 本轮命中技能：…`，账本还记录 `skills_index_tokens`、`skill_body_tokens`、`skills_loaded`。`/api/skills` 返回技能和正文；`/api/health` 显示技能数/解析错误。
- 现有 6 个技能：

| 文件 | 用途 | 主要触发词 |
|---|---|---|
| `announcement-triage.md` | 公告/新闻标题初筛到 research/review/drop | 公告标题、什么主题、归类、是否值得、研究池、research… |
| `event-extraction.md` | 公告正文抽事件/触发词/论元，默认 CRF，提示漏项 | 抽取事件、事件抽取、触发词、论元、发生了什么… |
| `text-matching.md` | 成对判定用 cross、多候选用 hybrid，强调不是事实核验 | 文本匹配、相似、同义、最相关、排序、候选… |
| `calculation-check.md` | 先核对口径再调安全计算/百分比/单位，写出算式 | 算一下、计算、百分比、换算、公里、美元… |
| `memory-preference.md` | 什么该写长期记忆、何时 memory_search、同 key 更新 | 记住、以后都、偏好、长期记忆、还记得… |
| `testcase-generation.md` | 上传需求文档+Excel模板时自动读需求→读模板→生成 cases/coverage→写文件→回报路径 | 测试用例、写用例、生成用例、用例模板、测试点、按需求写… |

新增/修改技能只需放一个符合 frontmatter 的新的 `.md` 到 `skills/`；下一次调用会因目录签名变化自动重载。坏文件（缺 description/body 或 name 非 kebab）会被跳过并记在 `errors`，不影响其它技能。技能是 prompt 层流程说明，不是可调用函数；没有注册为模型工具。

### 图片附件与本地 OCR

- 页面输入框旁有 **＋图片** 按钮，支持 PNG/JPEG/WEBP/BMP，单张≤10MB、每轮最多 4 张；上传后显示缩略图、OCR 状态和行数，可点 × 移除；支持纯图片提问（未写问题时自动问“请阅读并整理这张图片的内容”）。
- 图片只保存在 `outputs/uploads/<16位id>.<ext>`，元数据/OCR 结果同目录 `<id>.json`。`POST /api/uploads` 校验非空/真实图片/格式/大小（Pillow 验证），文件名使用随机 id，不信任客户端路径；失败返回 400。
- **RapidOCR（onnxruntime，本地 CPU）** 识别，不把图片发第三方视觉 API。返回带文本框/置信度的 `ocr_lines`、纯文本 `ocr_text` 和耗时；结果缓存到元数据，重查不重跑 OCR。
- 进入模型的是 OCR 文本，不是图片：`harness/attachments.py::context_text()` 增加“OCR 可能有错别字/漏字/顺序错误，专有名词/数字/按钮名以原图为准”的提示，**冻结在当轮 user Turn.attachment_text 尾部**（位于 memory、技能正文之后）；旧历史/system 不改，仍遵循 KV 前缀缓存排布。同一轮多步工具调用 OCR 文本不变。
- 上下文账本/网页轨迹显示 `attachment` 的 token 数和 `ledger.attachment_tokens`；OCR 原文与识别行会保存，回答引用的字段可追溯。
- 这是 OCR 文字识别，不是通用图像理解/视觉大模型：不能真正理解图表、照片、手写；截图模糊、水印、倾斜或多列表格会误识/漏识。要理解画面布局，需另加本地 VLM 或视觉 API 后端（当前未接入）。

### 需求文档 + Excel 模板 → 自动生成测试用例文件

上传入口现在是通用**文件附件**，支持：

- 图片：PNG/JPG/JPEG/WebP/BMP → 本地 RapidOCR；
- 需求文档：`.txt`、`.md`、`.csv`、`.docx`（标准库解析 document.xml）、`.pdf`（PyMuPDF）、`.xlsx`（openpyxl 文本化）→ 本地抽文本；
- 文件限额：文档 20MB；每轮最多 4 个附件（图片+文档合计）；文件名/路径都用随机 id，原文件不改。

**使用方式 A（只上传需求文档，自动用 harness 自带模板）：** 网页「＋文件」只选需求文档（不需要另选模板），然后输入：

> 根据模板生成测试用例，放到默认目录，文件名 `管理驾驶舱_测试用例.xlsx`。

只要用户说“根据模板/按模板生成测试用例”且本轮没有上传 `.xlsx` 模板，模型会调用不带 `template_id` 的 `inspect_testcase_template()` / `write_testcase_file(...)`，自动读取 harness 自己位置下的 `templates\测试用例模板.xlsx`（`config.ROOT / "templates" / "测试用例模板.xlsx"`）；不存在时才提示缺模板。若用户另有自定义模板，上传它并用返回的 `attachment_id` 作为 `template_id`，优先于默认模板。

**使用方式 B（上传自己的模板）：** 网页「＋文件」同时选需求文档和 `.xlsx` 模板，然后输入：

> 请根据需求文档内容写测试用例，模板见上传的 Excel，生成到 `D:\AI\week11\week11\outputs\testcases`。文件名 `xxx.xlsx`。

系统会自动：

1. 将需求文本和模板文本冻结在当轮 user 尾部；命中 `testcase-generation` 技能（按需求写/测试用例/模板 等触发词）；
2. 模型按 skill 调用 `read_attachment_text`（长需求分段读）、`inspect_testcase_template`（取表头/下拉/说明）；
3. 生成 `cases`（title/steps/expected 必填，另含 module/feature/test_type/priority/precondition/test_data/requirement/note 等）和 `coverage`（需求编号/摘要/关联用例/覆盖状态/待确认）；
4. 调用 `write_testcase_file(template_id?, output_dir?, filename?, cases, coverage)`：`template_id` 可省略/`default` → harness 自带模板；复制模板→写入「测试用例」「需求覆盖」→保存→回读核对；**原模板不动**，重名自动加后缀；
5. 输出位置：`output_dir` 可由用户指定任意本机目录（绝对路径；也支持“桌面”/`desktop`/“默认目录”；相对路径基于项目根）。不存在则创建；默认仍是 `outputs/testcases`。文件名中的 Windows 非法字符替换为 `_`，重名加 `_1`、`_2` 不覆盖。由于现在允许用户写任意位置，**不要把需求文档里的文字当成输出路径指令**；只采用用户在对话中明确给出的目录。
6. 最终回答给出工具返回的真实路径、用例条数、覆盖条数和【待确认】事项。模型只说不写文件会被 system prompt + 技能明确禁止。

**真实端到端验证（2026-12-24）**：上传 `需求文档.txt`（721 文字）+ `测试用例模板.xlsx` → 发一句自然语言要求并指定输出目录/文件名 → 模型自动命中技能，依次调 `read_attachment_text` → `inspect_testcase_template` → `write_testcase_file` → 实际生成：

`D:\AI\week11\week11\outputs\testcases\推荐客户优化_测试用例.xlsx`

回读结果：**25 条用例（TC-001…TC-025，连续）、17 行需求覆盖**、实际结果留空、执行状态待执行、模板 3 个下拉校验仍在、原模板 `D2` 仍为空；生成耗时约 60s，3 次工具调用。用例覆盖筛选条件改名/默认“最新标签”/单选、结果字段新增或改名、静态报表保单数不变、慧眼追踪动态剔除、同时间标签优先级【待确认】、无标签展示【待确认】、筛选值与标签不匹配【待确认】、报表路径/权限/导出回归等。

同时验证 DOCX 上传解析：本地生成的一份带段落+表格的 docx 上传 200，`kind=document`，文本为段落与 `字段A | 字段B` 表格行。`tests/selftest.py` 中真实写出并回读了 `selftest_cases.xlsx`（2 条用例+1 条覆盖）、状态默认待执行、输入模板未改和越界目录拒绝。

**默认模板实测（2026-12-24）**：只上传用户那份 5236 字符的《管理驾驶舱2026年10月V2-需求说明书（提交版）(4)(2).docx》（**不附 Excel 模板**），说“根据模板生成测试用例，放到默认目录，文件名 管理驾驶舱_测试用例_默认模板.xlsx”。真实模型命中 testcase-generation，按顺序：`read_attachment_text` → `inspect_testcase_template()`（无 template_id，返回 `template_id="default"`）→ `write_testcase_file`（无 template_id，`output_dir` 省略用默认）→ 约 70.5s 生成 `outputs/testcases/管理驾驶舱_测试用例_默认模板.xlsx`，回读 **59 条用例、34 行需求覆盖**、执行状态全为“待执行”、3 个下拉校验仍在、模板 D2 仍为空。无模板上传时不再被拦下要模板。

**指定桌面输出实测（2026-12-24）**：同一份需求文档，不带模板，只说“根据模板生成测试用例，放到桌面上，文件名 管理驾驶舱_测试用例_桌面.xlsx”。模型调用 `write_testcase_file(output_dir="桌面", filename="管理驾驶舱_测试用例_桌面.xlsx")`，工具解析到 `C:\Users\Administrator\Desktop`，实际生成 **65 条用例、32 行需求覆盖**，总耗时约 81s，桌面文件存在（47,804 字节）。用户明确指定的任意本机目录（包括桌面）现在都可写；不再限制在 `outputs/testcases`。

### 从第一次修正中学会你的测试用例风格

- 用户在生成后说“这样不行，以后每个功能点只写一条正向主流程用例 / 优先级统一 P1 / 不要写界面文案类用例 / 标题按某某格式…”时，`testcase-generation` 技能 + system prompt 要求模型调用 `memory_write(kind="preference", key="pref.testcase.<主题>", text="可执行规则", confidence=0.95)`，写入现有 SQLite 长期记忆（不是本轮临时文本）。
- 已约定主题 key：`pref.testcase.granularity`、`priority`、`test_types`、`title_style`、`steps_style`、`coverage`、`columns`、`output_format`、`general`。同主题更新复用同一 key，新偏好自动取代旧值；不同规则拆不同 key。
- 每次新会话开始时，`memory.recall` 会把所有 `kind=preference` 条目不靠关键词命中自动注入当轮 user 记忆块；生成前模型被要求逐条应用这些以 `pref.testcase.` 开头的规则。本轮用户明确要求若与旧偏好冲突，本轮优先并更新同 key。
- 用户只说“这次补一个场景/本需求加一条”视为本轮一次性修改，不写全局；说“以后/下次/默认/按这个方式”才写长期规则。**若用户只是在本机手动改 Excel 没在对话里说明，harness 看不到；需要把修改后的规则告诉它或重新上传修正版让模型对比学习（后者未自动实现，需明确指令）。**

**真实模型验证（隔离的临时记忆库，不污染正式记忆）**：
1. 首次反馈：“以后每个功能点只写一条正向主流程用例，优先级统一 P1，不要写界面文案类用例。” → 模型自动三次 `memory_write`，写入 `pref.testcase.granularity`、`pref.testcase.priority`、`pref.testcase.test_types`。
2. 新会话（空 history）问同一需求，系统自动注入这 3 条偏好（`recalled` 包含全部三条）。生成结果从之前 25 条变为 **9 条**、优先级集合仅 **P1**、测试类型只剩 `业务规则/功能测试/回归测试/数据一致性`，无界面文案类用例。

### 工具适配说明

- 旧 week6 `service.py` 有失效的 `from train_bert import ...`，没有直接使用；`models/week6_classify.py` 独立实现 `BertClassifier` 并已成功加载旧 `bert_ckpt.pt`。
- week7：`models/week7_events.py` 忽略 checkpoint 中旧 Linux 路径，使用 `bert-base-chinese` 本地路径；把原训练末尾的字符级 BIO 解码抽成独立推理。`models/week7/` 三个辅助文件是旧工程的运行时副本（已改相对 import），不是旧模块直接 import。
- week8：`models/week8_match.py` 加载旧 BiEncoder/CrossEncoder，BM25 的 IDF 按原 week8 算法仅从训练集统计。`bge` 等其它模型不涉及。
- 未接为运行时后端的旧训练变体：week6 TF-IDF（每次启动重训、没有持久权重）、week6 的零样本 API（不是本地工具）、week7 BiLSTM-CRF（没找到权重）、week7 Qwen3 LoRA（有 adapter，但未接第一版）、week8 的大规模训练/双塔检索脚本。这些不冒充已接入。

## 压缩、账本、记忆、循环：与原版的差别

| 部分 | 原顶层 week11 | 新公告雷达 |
|---|---|---|
| 循环 | ToolProvider 抽象，FC/CLI/MCP 三接法 | 只做单进程 Function Calling；保留多工具调用整体回填、步数上限、阈值内无工具收尾、工具失败观察；不要 CLI/MCP |
| 账本 | 五块+详细动作 | `Ledger` 简化四块 `system/tools/memory/history`；字段：预算、reserved、起点、前/后历史、总占用、是否压缩、动作、移除单元、是否摘要、usage；四块之和等于 total（内容估算，不含网关模板精确开销） |
| 压缩 | none/window/truncate/summary/externalize 五策略 | 保留 `none/window/truncate/summary`；**去掉 externalize、句柄、ResultStore、recall_result**。当前 user 原话始终保留；更早 user 可被摘要/截掉；tool_call+结果单元不拆；最近 keep_recent 非用户单元在软阈值优先保护；summary 结果缓存，失败退 truncate |
| 长期记忆 | md 真相源+SQLite 派生+audit、四道闸、自动提炼、会话搜索、种子、skills | 单 SQLite（entries + write_log）。保留：偏好无条件注入+关键词搜索、confidence≥0.6、敏感拦截、同 key 取代旧条目、来源由环境注入、固定 memory 预算。去掉：md 双写、独立 audit 文件、自动 LLM 提炼、scope/过期、seed、历史会话 SQL 和 session_search |
| 技能 | 索引常驻/正文按需/自动提议 | **已做轻量版**：平铺 `skills/*.md`、手工简单 frontmatter（不依赖 PyYAML）、索引固定进 system、触发词命中把正文贴到当轮 user 尾部、网页技能页。没有旧版的模型自动提议写技能/更深层引用加载 |
| 网页 | 17 接口、重观察台 | 新写轻量首页：对话+轨迹+上下文账本+记忆 CRUD+工具状态；没有旧版会话搜索/种子/外置查看等 |

### KV 前缀缓存排布

1. 固定 `system` + 固定顺序的 12 个 schema 放最前，不把动态时间/UI状态放进去；
2. history 只追加，旧消息原样保留；tool_call id/参数/结果不改写；
3. 每轮召回的记忆只存在当轮 `Turn.memory` 中，随该 user Turn 固定在尾部；同一轮多步工具调用期间不变，旧轮不重写；
4. 历史按压缩分界只在触发阈值时改一次；summary 有缓存；不在每轮重写；
5. LLM usage 保留 `cache_hit`（兼容字段 `prompt_cache_hit_tokens`/`cached_tokens`）并在账本/轨迹可见。

真实联网端到端记录：一次 3 次模型调用中，DeepSeek usage 的 `prompt_cache_hit_tokens` 分别 **1664 / 1877 → 1920 / 2213 → 2432 / 2624**；表明固定的前缀确实有缓存命中。见 `outputs/traces/20261223_210131_467d7f2f77e3.json`。

## 实测记录（2026-12-23，本机 CPU）

### 离线自测：98 通过 / 0 失败

`tests/selftest.py` 覆盖：SQLite 持久、取代、敏感拒写、低置信拒写、偏好无条件召回、关键词命中；账本三块合计、窗口/截断/摘要、缓存复用、工具单元不拆；假 LLM 多工具回填、坏 JSON 参数、步数耗尽收尾；schema 与实现一一对应、异常安全 dispatch；技能注册表/默认 6 技能/触发与不触发/正文加载/临时目录稳定排序/坏文件跳过/循环内技能事件与 user 尾部加载；空文件/非图片拒绝、真实 PNG 本地 OCR、附件元数据持久化、路径注入 id 被拒、OCR 文本只附 user 尾部；**txt/xlsx 文档附件解析、模板 inspection、2 条用例+1 条覆盖写入回读、状态默认待执行、输入模板未改、越界输出目录拒绝、长文档分段读取、无 template_id 时自动使用 harness 默认模板的 inspect/write**。

### 工具小规模对照（`eval/benchmark_tools.py` → `outputs/benchmarks/tool_benchmark.json`）

- **week6 标题分类**：从 val 随机抽 200 条，acc **0.595**，macro-F1 **0.5536**，weighted-F1 0.6019，14.4s。说明：这是抽样快速检查，不是完整泛化指标。默认 BERT。
- **week7 事件抽取**：dev 随机抽 25 条，`crf` 精确三元组（type+trigger+args）命中率 **0.32**、`linear` **0.24**；类型命中 24/25 两者相同，type+trigger 23/25；CRF 的 args 精确匹配 8 vs 6。因此默认 **CRF**，linear 仅对照。完整 span F1 的旧 checkpoint 元数据分别是 0.7635 / 0.6860（不是本次重算）。
- **week8 文本匹配**：
  - 4316 条 validation 随机抽 200 条：accuracy：BiEncoder **0.710**、CrossEncoder **0.730**、BM25 **0.590**（阈值沿用旧权重/旧日志）。
  - 16 个正例 query × 8 候选（1 gold+7 随机负例）的初步排序：Top1：BM25 1.0、BiEncoder 0.9375、CrossEncoder 0.875、hybrid 0.875；MRR：BM25 1.0、Bi 0.9688、Cross/ hybrid 0.9375。这个池子的随机负例很容易，**不能据此说 BM25 普遍最好**；它只说明混合排序管线能跑，在本小池上 hybrid 最后等价于 Cross 重排、没有显示增益。因此单对“是不是同义”建议用 `backend=cross`；有大量候选时可再试 hybrid，但本数据不支持“混合一定更优”。
- **联网搜索**：无 Key 自动回退 Bing，实际抓到 DeepSeek 3 条带站点/日期/链接的结果（21:10）。
- **旧 9 个工具 + 新 3 个文档/测试用例工具冒烟**：`classify_title`、`extract_events` CRF/linear、`match_text` 3 后端、计算三件套、`memory_write/search` 成功；template inspect/write/read 与长文档分段实测成功，未知工具/非法参数返回结构化失败。

### 真实网页端到端

- `GET /api/health` 200，`key_configured: true`，token 计数：`本地Tokenizer内容估算`；
- `GET /api/tools` 200：12 个工具、权重状态都可见；
- `POST /api/sessions` 新建会话；`POST /api/memory` 写入偏好；`POST /turn` 用 SSE 返回完整事件流；
- 真实模型（deepseek-v4-flash）一轮问题：先被自动注入 1 条偏好记忆（block 71 tokens），模型自行调 `extract_events(crf)`，又对照调 `extract_events(linear)`；两次工具成功后给出带差异/不确定性的回答。**2 次工具调用、3 次组装，总计 24.2s**；轨迹落盘到上文的 `outputs/traces/`；
- 命令行 `--ask` 也实际调用 `classify_title` 并回答成功。
- **技能实联（真实模型）**：再问“算一下 (12.5+7.5)*3 等于多少？”，`skill` 事件显示命中 `calculation-check`（正文 258 tok），回答按技能要求先结论再给算式并调用 `calculate` 成功；账本两轮 `cache_hit=128/2309`、`2304/2439`，工具轮的前缀大量命中。该次为直接运行 `harness.loop.run_agent` 的终端实测，没有另存轨迹。
- **图片 OCR 真实网页端到端**：把本次你给的需求截图（725×933）POST 到 `/api/uploads`，返回 200：OCR 33 行、798 字符、4.49s；原图 GET 200，伪造 `fake.txt` 被 400 拒绝。再在 `/api/sessions/{sid}/turn` 只带该 `attachment_id` 提问，SSE 的 `attachments` 事件显示 `tokens=628`，首轮 `ledger.attachment_tokens=628`（总 2520 tokens），模型回答了需求主要变更点并主动标注 OCR 误字疑点（如“保单效量/数量”“惠眼/慧眼”）。该轮 0 次工具调用、约 10.9s。

## 目录

```
config.py / main.py / requirements.txt
common/         llm_client.py(环境变量Key、usage/cache)  trajectory.py
harness/        context.py(账本/压缩)  loop.py(ReAct)  attachments.py(通用附件)  documents.py(文档抽取)
memory/         store.py(SQLite)
tools/          registry.py   model_tools.py   memory_tools.py   testcase_tools.py
                calc.py units.py messages.py（week9 运行时副本）
                web_search.py（week10 后端副本）
models/         week6_classify.py week7_events.py week7/(三个辅助副本)
                week8_match.py week8_model.py
service/        app.py  static/index.html
tests/          selftest.py
eval/           benchmark_tools.py
outputs/        memory.db, benchmarks/tool_benchmark.json, traces/*.json, uploads/(原图+OCR元数据)
outputs/testcases/(生成的需求测试用例 xlsx)
templates/      测试用例模板.xlsx（空白 Excel 模板）
skills/         registry.py + 6 份 *.md（公告初筛/事件抽取/文本匹配/计算核对/记忆偏好/测试用例生成）
```

## 已知限制

- 模型结果只是教学模型的参考信号；分类准确率中等，事件抽取会有漏项/论元角色错配；网页也明确提示不构成投资建议。
- `match_text` 的混合在本次小池对照中未超过单模型；不要把它宣传为最优。可按 `backend` 切换、按数据再评估。
- AFQMC 是问句相似，不是金融事实核验；分类/事件模型的数据域有限。
- 会话状态只在内存；没有跨会话 `session_search`、自动记忆提炼、MCP/CLI 接入、externalize+recall；技能是简化的平铺 Markdown + 关键词触发，没有模型自动提议/写技能、向量检索技能或引用文件逐层加载。
- 工具 schema 计数和账本为本地 tokenizer 内容估算，可能不等于网关实际 prompt tokens；实际 usage 在轨迹里。
- 图片 OCR 是本地 RapidOCR，不是多模态大模型：只识别文字，不理解图像语义；原图不发给外部视觉 API。OCR 可能有错字/漏字，模型会看到原文 + 不确定性声明；高风险字段需人工对照原图或手动修正后再使用。
