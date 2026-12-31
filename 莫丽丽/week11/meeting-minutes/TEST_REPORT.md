# 测试报告：meeting-minutes Skill

- 测试日期：2026-10-18
- Skill 路径：`F:\deepseek_hamess\code\.dsh\skills\meeting-minutes`
- 测试环境：Windows 11（10.0.26200），Python 3.12.14（DSH 内置运行时），python-docx 1.2.0，FFmpeg/ffprobe（`git-2019-10-22`，经 `config.local.json` 指向本机已有构建）
- 未安装/未配置：LibreOffice、antiword、faster-whisper、openai SDK、任何 API 密钥、真实会议录音
- 测试数据：大部分为运行时合成（WAV 正弦波、DOCX、RTF/HTML 伪装 .doc、台账 JSON）；另含用户提供的转写稿 `C:\Users\Mo LiLi\Desktop\测试.txt`。**未上传任何音频到远程服务，未调用任何外部 API**；转写稿仅在本机脚本与当前 DSH 会话中处理。

## 1. 结论摘要

| 项目 | 结果 |
|---|---|
| 静态语法检查（`compileall`，11 个脚本 + 测试） | 通过 |
| 默认自动化测试 | **65 项：64 通过，0 失败，1 跳过**（跳过项为 3 小时长音频计划，默认不跑） |
| 3 小时分段专项测试（`MEETING_MINUTES_LONG_TEST=1`） | **3 项全部通过**（含真实 3 小时 MP3 的归一化与 12 段计划） |
| 端到端流程（文档 → 音频 → 转写 → 合并 → 台账 → 校验 → Markdown/DOCX） | 通过，产物见第 4 节 |
| 真实转写稿端到端（用户提供的 TXT） | **通过**：51 个时间片段、4 个行动项、纪要 0 错误/0 警告，产物见 3.7 节 |
| Harness Skill 发现 | **通过**：创建 `SKILL.md` 后，本会话 skill 目录自动出现 `meeting-minutes`，无需重启 |
| 硬编码机器路径扫描 | 脚本中无机器特定绝对路径（仅通用 `C:\Program Files` 候选） |
| 密钥扫描（`sk-…`） | 未发现 |
| `SKILL.md` 大小 | 6,362 字节（低于 8 KB 建议值） |

## 2. 自动化测试清单

测试入口（均在 skill 根目录执行；`run.cmd` 自动定位 DSH 内置 Python）：

```powershell
.\scripts\run.cmd tests\run_tests.py -v                       # 默认 65 项
$env:MEETING_MINUTES_LONG_TEST = "1"
.\scripts\run.cmd tests\run_tests.py -v test_long_audio_plan.py
```

| 测试模块 | 数量 | 覆盖内容 | 结果 |
|---|---|---|---|
| `test_extract_document.py` | 15 | UTF-8 BOM/CRLF、GB18030、UTF-16 BOM、空文件；Markdown 标题/列表/表格与标注；DOCX 标题/列表/表格/元数据；损坏 DOCX；`.docx` 伪装 `.doc`；无转换器的 OLE `.doc` 明确报错；RTF/HTML 伪装的 `.doc` 尽力解析；CLI 退出码与 block map | 全部通过 |
| `test_transcript_formats.py` | 9 | SRT/VTT 时间码、`<v 说话人>` 标签、NOTE 块忽略、坏时间码警告、纯文本“序号/说话人/时间/文本”格式、普通笔记不误判、CLI 与清单集成 | 全部通过 |
| `test_prepare_inputs.py` | 4 | DOCX+MD+WAV 统一清单、表格内容进入 `sources.md`、音频元数据与建议命令；失败文档不阻断其他输入；重复内容 SHA-256 警告；不支持扩展名拒绝 | 全部通过 |
| `test_audio_pipeline.py` | 5 | 130 秒 WAV 的 FFmpeg 归一化、3 段重叠计划、命令后端逐段转写、全局时间偏移、合并去重；失败片段退出码 3 与记录；缺 faster-whisper 时退出码 2；损坏音频拒绝 | 全部通过 |
| `test_merge_transcript.py` | 7 | 中英文边界去重、短串不误判；片段级重叠丢弃与全局时间；纯文本块去重；失败片段保留；说话人标签分片段命名 | 全部通过 |
| `test_merge_ledger.py` | 7 | 重复行动项合并与来源合并；负责人/截止日期冲突标记；决策去重且“已确认”不被后续“待确认”降级；状态按时间更新；未知字段保留“未说明”；Parking Lot 默认负责人；CLI 输出冲突 | 全部通过 |
| `test_validate_minutes.py` | 10 | 示例纪要通过；缺章节、缺列、非法状态、空负责人/空行动表、模板占位符、非法决策状态均报错；“未说明”可用；子标题归属章节 | 全部通过 |
| `test_output.py` | 5 | Markdown→DOCX 标题/5 个表格/中文字体/表头重复；finalize 命名与校验报告；无日期不编造；非法草稿/非法日期拒绝；默认拒绝覆盖 | 全部通过 |
| `test_long_audio_plan.py` | 3 | 远端上传限制下的自动分段计算；本地默认 900 秒；**真实 3 小时 MP3** 的 12 段计划（默认跳过，专项运行通过） | 默认 2 通过 + 1 跳过；专项 3 通过 |

> 统计口径：默认运行 `Ran 65 tests ... OK (skipped=1)`；专项把被跳过的 1 项启用后 `Ran 3 tests ... OK`。两次运行均实际执行，日志见下节。

## 3. 实际执行记录

### 3.1 语法检查

```text
.\scripts\run.cmd -m compileall -q scripts tests
exit=0
```

### 3.2 默认测试套件

```text
.\scripts\run.cmd tests\run_tests.py
Ran 65 tests in 13.822s
OK (skipped=1)
合计：65 项，失败 0，错误 0，跳过 1
```

跳过项说明：`test_three_hour_audio_plan` 默认关闭，避免每次测试都生成 3 小时音频。

### 3.3 3 小时长音频专项

```text
$env:MEETING_MINUTES_LONG_TEST = "1"
.\scripts\run.cmd tests\run_tests.py test_long_audio_plan.py
Ran 3 tests in 10.352s
OK
```

实测计划（`plan.json`）：

- 源文件：10800.072 秒（3:00:00.072），32 kbps MP3，41.2 MB
- 归一化：单声道 16 kHz / 64 kbps MP3，82.4 MB
- 分段：**12 段 × 900 秒，重叠 5 秒**，最后一段吸收 MP3 编码器带来的 0.072 秒尾差（原实现会产生 0.072 秒的第 13 段，已修复）
- 首段 `00:00:00–00:15:05`，第二段 `00:14:55–00:30:05`，末段核心结束于 `03:00:00.072`
- 每个内部片段跨度 910 秒（900 + 两侧各 5 秒重叠），未超过任何单请求上限假设

远端自动分段单元测试：24 MB 上限、3 小时、64 kbps 条件下，计算出的单段大小 ≤ 上限的 90%。

### 3.4 端到端流程（合成材料，无外部 API）

```text
prepare_inputs.py  → 文档 1 成功、音频 1 待转写、失败 0
transcribe_audio.py (command 后端 + 测试假后端) → 3/3 段成功
merge_transcript.py → 4 个时间片段，去重 72 字符
merge_ledger.py → 2 段台账，2 个行动项，1 个决策，合并重复 5 条，冲突 0
validate_minutes.py → 9 章节 / 5 表格 / 11 时间戳 / 0 错误 / 0 警告
finalize_minutes.py → Markdown + DOCX + validation.json
```

产物（位于工作区临时目录，不属于正式输出）：

| 产物 | 大小 | 说明 |
|---|---|---|
| `.tmp/meeting-minutes/e2e/prep/manifest.json` | 3.0 KB | 统一输入清单 |
| `.tmp/meeting-minutes/e2e/prep/sources.md` | 7.5 KB | 模型可读的统一来源 |
| `.tmp/meeting-minutes/e2e/transcript/transcript.json` | 4.2 KB | 3 段转写 + 全局时间 + 完整性 |
| `.tmp/meeting-minutes/e2e/transcript/merged.json` | 3.1 KB | 去重后的全局转写 |
| `.tmp/meeting-minutes/e2e/ledger.merged.json` | 4.6 KB | 台账合并结果 |
| `.tmp/meeting-minutes/e2e/output/会议纪要_移动端_2.0_版本评审_2026-10-14.md` | 5.3 KB | 最终纪要 |
| `.tmp/meeting-minutes/e2e/output/会议纪要_移动端_2.0_版本评审_2026-10-14.docx` | 40.8 KB | Word 版（12 标题 / 5 表格） |
| `examples/sample-minutes.docx` | 40.5 KB | 示例纪要 DOCX 成品 |

> 该端到端运行中的转写内容来自**确定性假后端**，只验证管线，不代表真实语音识别质量；最终纪要使用 `examples/sample-minutes.md` 验证校验与导出。

### 3.5 Harness 发现验证

创建 `SKILL.md` 后，本会话的可用 skill 目录在下一次模型步骤自动出现：

```text
meeting-minutes: 把会议录音（MP3/M4A/WAV 等）与 DOCX/DOC/MD/TXT 材料整理成有证据、
可追溯的标准会议纪要，含决策记录、行动项、Parking Lot、风险与来源位置。…
```

这满足 DSH 的项目级发现机制：`<工作区>/.dsh/skills/<名字>/SKILL.md`，frontmatter 合法，目录只扫描一层。未重启应用。

### 3.6 静态检查

| 检查 | 命令/方法 | 结果 |
|---|---|---|
| 机器路径 | `Select-String -Pattern 'F:\\|C:\\|EVCapture' scripts/*.py` | 仅 `_common.py` 的通用 `C:\Program Files` 候选，无 `F:\…`、无 EVCapture |
| 密钥 | 扫描 `sk-…` | 无 |
| 配置 | `config.example.json` 不含密钥；`config.local.json` 仅工具路径 | 合规 |
| 相对资源 | 脚本用 `Path(__file__).resolve()` 定位 `references/`、配置与工作区 | 通过 |
| 输出位置 | 默认 `output/`、`.tmp/meeting-minutes/` | 未写入 `.dsh` |

### 3.7 真实转写稿端到端（用户提供的 `测试.txt`）

用户提供的文件不是 SRT/VTT，而是常见的纯文本格式：`序号 / 说话人 / 开始时间 / 文本`，且字幕块之间没有空行。为此新增了 `parse_plain_transcript()` 并在真实文件上验证。

| 步骤 | 实际结果 |
|---|---|
| 输入 | `C:\Users\Mo LiLi\Desktop\测试.txt`，16,309 字节 / 204 行，UTF-8 |
| 格式识别 | 纯文本时间戳转写；51 个片段，时间轴 00:02:33–00:19:28；说话人仅 `说话人1/2` |
| `prepare_inputs.py` | 1 个文档 `status=ok`，0 个音频，6,532 字符；2 条预期警告（结束时间按下一段估算、说话人标签非真实姓名） |
| 证据台账 | 2 个分段：`T1` 薪酬/转正/绩效，`T2` 发放/社保/轮岗/食宿/入职/答复 |
| `merge_ledger.py` | 2 段、4 个行动项、0 个决策、3 个 Parking Lot、0 个冲突（纪要中的 D-01 仅记录“未形成正式决策”） |
| `validate_minutes.py` | 9 章节 / 5 表格 / 28 个时间戳 / **0 错误 / 0 警告** |
| `finalize_minutes.py` | Markdown + DOCX + validation.json，保存到 `output/`；因无会议日期，文件名不含日期 |

产物：

- `F:\deepseek_hamess\code\output\会议纪要_2026_届管培生_Offer_沟通.md`
- `F:\deepseek_hamess\code\output\会议纪要_2026_届管培生_Offer_沟通.docx`
- `F:\deepseek_hamess\code\output\会议纪要_2026_届管培生_Offer_沟通.validation.json`

内容说明：这是 HR 向 2026 届管培生候选人说明薪酬、绩效、轮岗、食宿与入职流程的通话，不是有正式表决的会议。纪要中：

- 没有把薪酬政策写成“决策”，决策表明确标注“未形成正式决策”；
- 4 个行动项分别对应候选人答复、HR 收集资料发起审批、微信提问、入职前体检；
- 候选人姓名、会议日期、时区均写“未说明”，没有根据“丽丽”等称呼推断姓名；
- 金额与比例标注了转写噪声，建议与正式 Offer 核对。

## 4. 功能验证矩阵

| 能力 | 状态 | 依据 |
|---|---|---|
| DOCX 正文/标题/列表/表格提取 | ✅ 已验证 | `test_docx_headings_lists_tables_and_metadata` |
| DOCX → DOCX roundtrip（导出后再解析） | ✅ 已验证 | `test_markdown_to_docx_preserves_headings_and_tables` |
| MD 标题/列表/表格保留 | ✅ 已验证 | `test_headings_lists_and_tables_preserved` |
| TXT BOM/编码/换行 | ✅ 已验证 | UTF-8 BOM、GB18030、UTF-16、空文件测试 |
| SRT/VTT 转写稿 | ✅ 已验证 | 时间码、`<v 说话人>`、NOTE、坏时间码警告、清单集成（9 项转写格式测试） |
| 纯文本“序号/说话人/时间/文本”转写稿 | ✅ 已验证 | 真实 51 段文件；结束时间按下一段估算，说话人标签不当作姓名 |
| 真实转写稿 → 纪要 → DOCX | ✅ 已验证 | 3.7 节，0 错误/0 警告 |
| 旧版 `.doc`（OLE） | ⚠ 失败路径已验证，转换未验证 | 缺 LibreOffice/antiword 时明确报错；真实转换需安装工具 |
| `.doc` 实为 RTF/HTML/DOCX | ✅ 已验证 | 两个 fallback 测试 |
| 音频时长/编码探测 | ✅ 已验证 | WAV/MP3 探测测试 |
| 长音频归一化/分段/重叠 | ✅ 已验证（130 秒 + 3 小时计划） | 音频管线测试、长音频专项 |
| 命令后端逐段转写 | ✅ 已验证（假后端） | 3/3 段、全局时间偏移 |
| 失败片段记录/退出码 3 | ✅ 已验证 | `FAKE_ASR_FAIL=chunk_002` |
| 缺识别后端退出码 2 | ✅ 已验证 | faster-whisper 未安装路径 |
| 真实 faster-whisper 转写 | ❌ 未验证 | 未安装模型/包 |
| 真实 OpenAI/兼容接口 | ❌ 未验证 | 无 SDK、无密钥（且不应擅自上传） |
| 说话人区分 | ❌ 未端到端验证 | 仅 openai 后端支持；测试检查了标签分片段命名 |
| 重叠去重（片段/文本） | ✅ 已验证 | 7 个合并测试 |
| 台账去重/冲突/状态更新 | ✅ 已验证 | 7 个台账测试 |
| 八章节结构校验 | ✅ 已验证 | 10 个校验测试 + 示例通过 |
| 行动项七列/状态词表 | ✅ 已验证 | 缺列、非法状态、空值均报错 |
| 未知信息“未说明/待确认” | ✅ 已验证 | 空负责人报错、未说明通过 |
| DOCX 导出（中文/表格/页码） | ✅ 结构验证 | XML 含 `Microsoft YaHei`、`tblHeader`、Table Grid；未在 Word UI 目测 |
| finalize 命名/日期策略 | ✅ 已验证 | 有日期/无日期/非法日期/覆盖拒绝 |
| Harness 发现 | ✅ 已验证 | skill 目录自动出现 |
| 真实 2–3 小时会议语音识别质量 | ❌ 未验证 | 无真实录音与识别后端 |
| 多音频同场会议联合分析 | ⚠ 仅逻辑支持 | 未用真实多录音验证；文档要求有证据才合并 |

## 5. 未验证项与补齐方式

1. **faster-whisper 实际转写**
   - 现状：`import faster_whisper` 失败，脚本按设计退出码 2 并提示安装。
   - 补齐：`python -m pip install faster-whisper`，在 `config.local.json` 设 `asr.backend=faster-whisper`，用 `--plan-only` 先确认分段，再对一段 10–15 分钟真实录音试跑。
   - 需要：可用的真实录音、模型下载网络或本地模型目录、足够磁盘（large-v3 约数 GB）。
2. **远程 OpenAI/兼容服务**
   - 现状：未安装 `openai`、无密钥；未上传任何音频。
   - 补齐：`pip install openai`，在 shell 设置 `OPENAI_API_KEY`（或自定义 `api_key_env`），配置 `base_url`/模型后运行；先确认服务商支持音频转写接口与数据处理条款。
3. **LibreOffice/antiword 转换真实 `.doc`**
   - 现状：本机两者都没有，已验证失败提示与 RTF/HTML 兜底。
   - 补齐：安装 LibreOffice，把 `soffice` 写入 `config.local.json` 的 `tools.soffice`，用真实 `.doc` 跑 `extract_document.py`。
4. **真实 2–3 小时会议录音**
   - 现状：已用真实 3 小时 MP3 验证分段计划；转写管线用 130 秒合成音频 + 假后端。
   - 补齐：提供一段真实长录音和识别后端，运行 `transcribe_audio.py` 后检查 `complete/failed_chunks`，再走台账与纪要流程。
5. **Word 中的最终排版**
   - 现状：DOCX 结构、表格、字体、表头重复、页码字段已通过 XML 与再解析验证。
   - 补齐：在 Microsoft Word 打开 `examples/sample-minutes.docx` 目测分页、列宽与中文字体。
6. **说话人区分**
   - 现状：仅 openai `--diarize` 路径实现；无凭据未验证。
   - 补齐：配置远程后端后加 `--diarize`，并人工核对标签不能当姓名。

## 6. 已知限制

- DOCX 只提取正文段落与表格；批注、修订记录、文本框、图片内文字（OCR）不处理。
- `.doc` 的 antiword 路径会丢失标题层级与表格；RTF/HTML 兜底为尽力解析，均会写入警告。
- 语音识别时间戳依赖后端；纯文本后端只能按片段估算时间范围，并会标注。
- `merge_ledger.py` 以 0.88 文本相似度判定重复；语义相同但措辞差异大的行动项可能不合并，需要人工复核 `notes/conflicts`。
- `validate_minutes.py` 只做结构与字段校验，不能证明内容真实；事实核对必须对照原始材料。
- 摘要与议题质量取决于模型对长台账的整合能力；工作流强制分块取证，但无法完全消除模型误读。
- `finalize_minutes.py` 用 `--title` 命名文件，但不会改写正文 H1；两者不一致时需自行修正草稿。
- 不支持 PDF、PPTX、XLSX 作为会议材料（可先转成 DOCX/MD/TXT）。

## 7. 复现测试

```powershell
cd "F:\deepseek_hamess\code\.dsh\skills\meeting-minutes"
.\scripts\run.cmd -m compileall -q scripts tests
.\scripts\run.cmd tests\run_tests.py -v

# 3 小时分段专项（会生成约 125 MB 临时文件）
$env:MEETING_MINUTES_LONG_TEST = "1"
.\scripts\run.cmd tests\run_tests.py -v test_long_audio_plan.py
Remove-Item Env:MEETING_MINUTES_LONG_TEST
```

测试临时目录：`F:\deepseek_hamess\code\.tmp\meeting-minutes\tests`（可随时删除）。

## 8. 测试过程中发现并修复的问题

| 问题 | 现象 | 修复 |
|---|---|---|
| MP3 编码器尾差 | 3 小时音频产生 0.072 秒的第 13 段 | 小于 2 秒的尾段合并进上一段，仍保留完整时间范围 |
| NFKC 破坏中文标点 | 合并后“，”变成“,” | 输出文本改用 NFC，仅匹配键使用 NFKC |
| 重复内容被整段误删 | 跨边界但含新内容的片段可能被清空 | 片段结束超过核心区时保留原文，只裁剪重叠前缀 |
| 乱序本地时间 | 测试误把片段内相对时间当全局时间 | 明确 `transcript.json` 契约为全局时间；测试修正 |
| 状态“已完成”被后续“待确认”覆盖 | 决策状态可能被降级 | 决策状态已确认后拒绝降级；行动状态按时间更新并记录 notes |
| 无 BOM UTF-16 | 可能按 UTF-8 误解码 | 增加 NUL 分布启发式检测 |
| 测试临时目录不可写 | `mkdtemp` 的 0700 ACL 被沙箱拒绝 | 改用继承 ACL 的普通 `mkdir` + UUID |
