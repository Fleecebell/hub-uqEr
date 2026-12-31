# Meeting Minutes Skill

把会议录音与文档整理成**有证据、可追溯**的中文/原文语言会议纪要。面向 DeepSeek Harness 的 Skill 目录规范实现，脚本与模板全部随 skill 移动，不依赖固定启动目录或硬编码绝对路径。

- Skill 路径：`F:\deepseek_hamess\code\.dsh\skills\meeting-minutes`
- 默认输出：`F:\deepseek_hamess\code\output`
- 中间产物：`F:\deepseek_hamess\code\.tmp\meeting-minutes`

## 1. 功能范围

| 能力 | 实现 |
|---|---|
| 输入 | MP3/M4A/WAV/AAC/FLAC/OGG/OPUS/WMA/AMR，常见视频容器音轨；DOCX/DOC/MD/TXT；**SRT/VTT 转写稿**；**“序号/说话人/时间/文本”纯文本转写** |
| DOCX | 标题、段落、列表、表格按顺序提取；输出正文 + 段落索引 block map |
| DOC | 优先 LibreOffice 转 DOCX；无 LibreOffice 时尝试 antiword；失败明确报错（本机未安装，见限制） |
| MD/TXT | BOM、UTF-8/GB18030/Big5/CP1252/UTF-16、CRLF 归一化；保留标题/列表/表格；识别纯文本时间戳转写 |
| SRT/VTT | 解析字幕块，保留 `HH:MM:SS` 时间码与 `<v 说话人>` 标签，输出可直接引用的转写文本 |
| 长音频 | FFmpeg 归一化 + 动态重叠分段 + 逐段识别 + 全局时间戳 + 失败记录 + 断点续跑 |
| 语音后端 | `faster-whisper`（本地）、`openai`（远程，可选）、`command`（任意自定义命令） |
| 分析 | 四阶段：分段证据台账 → 全局合并去重/冲突标记 → 起草 → 校验 |
| 输出 | Markdown；可选 DOCX（标题、表格、中文字体、页码） |
| 校验 | 章节完整性、七列行动项、状态词表、未知信息标记、模板占位符 |

## 2. 安装

### 2.1 Python 依赖

```powershell
cd "F:\deepseek_hamess\code\.dsh\skills\meeting-minutes"
.\scripts\run.cmd -m pip install -r requirements.txt
```

`requirements.txt` 只有 `python-docx`（文档解析与 DOCX 导出）。语音识别依赖按需安装：

```powershell
.\scripts\run.cmd -m pip install -r requirements-asr.txt
```

> `scripts\run.cmd` 会优先使用 `MEETING_MINUTES_PYTHON`，其次自动查找 DSH 内置运行时（已含 python-docx），最后回退到 PATH。用 `.\scripts\run.cmd -c "import docx"` 确认。

### 2.2 如果已经有转写稿

**不需要安装语音识别，也不需要任何 API key。** 直接上传转写稿即可：

| 转写稿格式 | 支持情况 | 说明 |
|---|---|---|
| `.txt` / `.md` | ✅ | 纯文本；支持“序号/说话人/开始时间/文本”的常见转写导出格式，没有时间戳时来源只能写片段位置 |
| `.docx` / `.doc` | ✅ | `.doc` 仍需 LibreOffice/antiword |
| `.srt` / `.vtt` | ✅ | 保留原始时间码与 `<v 说话人>` 标签，最适合证据追溯 |

```powershell
.\scripts\run.cmd scripts\prepare_inputs.py "会议.srt" "议程.docx" "参会名单.txt" --language zh
```

`prepare_inputs.py` 会把 SRT/VTT 转成：

```markdown
- [00:00:01–00:00:04] 主持人：大家好，今天讨论预算。
- [00:00:04–00:00:08] 王强：存储扩容需要 120 万。
```

之后直接进入证据台账、合并、起草、校验；**不要再运行 `transcribe_audio.py`**。如果同时上传录音，录音只用于核对时间点，不需要重复转写。若你的转写工具导出的是其他格式（如 JSON），请提供样片，可扩展解析器或先导出为 SRT/TXT。

### 2.3 FFmpeg（音频必需）

`ffmpeg` 与 `ffprobe` 必须在 `PATH`，或在 `config.local.json` 的 `tools.ffmpeg/tools.ffprobe` 指定，或设置 `MEETING_MINUTES_FFMPEG` / `MEETING_MINUTES_FFPROBE` / `MEETING_MINUTES_TOOL_DIRS`。

本机 `config.local.json` 已指向已存在的 FFmpeg（`F:\software\EVCapture\EVCapture`）。该文件是**本机配置**，复制 skill 到其他机器时应改成目标机器的路径或删除。

### 2.4 LibreOffice（旧版 .doc，可选）

`soffice` 在 `PATH` 或 `config.local.json` 的 `tools.soffice`。没有 LibreOffice 时 `.doc` 会失败并说明原因，其他格式不受影响。

### 2.5 语音识别后端

详见 `references/asr-backends.md`，三种方式：

1. **本地 faster-whisper（推荐）**
   ```powershell
   .\scripts\run.cmd -m pip install faster-whisper
   ```
   `config.local.json` 中 `asr.backend` 设为 `faster-whisper`。首次使用会下载模型。
2. **远程 OpenAI 兼容接口**
   ```powershell
   $env:OPENAI_API_KEY = "<在你的 shell 设置，绝不写入文件>"
   ```
   `asr.backend` 设为 `openai`，可配置 `base_url`。音频会上传到该服务，请自行确认数据处理方式。
3. **自定义命令**：`asr.backend` 设为 `command`，配置 `asr.command.argv` 或运行时传 `--command-template`。占位符与输出契约见文档。

## 3. 如何在 DeepSeek Harness 中发现和调用

Skill 已被 Harness 自动发现（本会话的 skill 目录已出现 `meeting-minutes`，无需重启）。目录结构为 `<工作区>/.dsh/skills/meeting-minutes/SKILL.md`，frontmatter 含 `name`、`description`，并显式允许用户与模型调用：

```yaml
user-invocable: true
disable-model-invocation: false
```

调用方式：

- **用户显式调用（推荐，最可靠）**：在输入框输入 `/` 打开技能菜单，选择 `meeting-minutes`；或直接发送：
  ```text
  /meeting-minutes 用这个转写稿生成会议纪要，并生成 Word：C:\path\测试.txt
  ```
  `/meeting-minutes` 是技能引用，Harness 会把技能目录暴露给模型并邀请加载 `SKILL.md`；随后模型仍会实际调用本 skill 的脚本。
- **自然语言**：直接说“用 meeting-minutes 技能把这段会议录音和议程整理成会议纪要，并生成 Word”。描述清楚任务通常可自动选中；但不保证每次自动加载。
- **模型自动选择**：模型看到 skill 目录中的名称和描述，在任务匹配时调用 `skill` 工具加载。目录摘要可见不等于一定执行；以最终产物和校验结果为准。
- **手动执行脚本**（不经过模型编排）：
  ```powershell
  cd "F:\deepseek_hamess\code\.dsh\skills\meeting-minutes"
  .\scripts\run.cmd scripts\prepare_inputs.py "F:\path\录音.m4a" "F:\path\议程.docx" --language zh
  ```

> Skill 不是独立的可执行工具，也没有单独的“运行”按钮。它的“调用”指加载 `SKILL.md` 指令；真正的解析、转写、校验由模型按指令调用 `scripts/` 完成。

## 4. 典型运行流程

```powershell
cd "F:\deepseek_hamess\code\.dsh\skills\meeting-minutes"

# 1) 清单 + 文档提取 + 音频探测
.\scripts\run.cmd scripts\prepare_inputs.py "会议录音.m4a" "议程.docx" "参会名单.txt"

# 2) 音频转写（manifest 中会给出实际命令）
.\scripts\run.cmd scripts\transcribe_audio.py "会议录音.m4a" --output-dir "..\..\..\.tmp\meeting-minutes\transcript\会议录音"
.\scripts\run.cmd scripts\merge_transcript.py "..\..\..\.tmp\meeting-minutes\transcript\会议录音\transcript.json"

# 3) 分块提取 *.ledger.json 后合并（由 Agent 按 references/workflow.md 完成）
.\scripts\run.cmd scripts\merge_ledger.py --ledger-dir "..\..\..\.tmp\meeting-minutes\ledgers"

# 4) 起草 draft.md，然后校验并保存
.\scripts\run.cmd scripts\validate_minutes.py "..\..\..\.tmp\meeting-minutes\draft.md"
.\scripts\run.cmd scripts\finalize_minutes.py "..\..\..\.tmp\meeting-minutes\draft.md" `
  --title "季度产品评审" --date 2026-10-14 --docx --overwrite
```

> 上面的相对路径只是示例；实际执行时用绝对路径或相对当前目录的路径均可，脚本内部资源定位基于脚本自身位置。

## 5. 目录结构

```
meeting-minutes/
├─ SKILL.md                    # Harness 入口（frontmatter + 工作流）
├─ README.md                   # 本文件
├─ TEST_REPORT.md              # 测试记录与未验证能力
├─ requirements.txt            # 核心依赖
├─ requirements-asr.txt        # 可选语音依赖
├─ config.example.json         # 配置样例（不含密钥）
├─ config.local.json           # 本机配置（工具路径；换机需修改）
├─ scripts/
│  ├─ run.cmd                   # 自动定位 DSH 内置 Python 的启动器
│  ├─ _common.py               # 路径/配置/工具发现/子进程
│  ├─ prepare_inputs.py        # 统一输入清单与预处理
│  ├─ extract_document.py      # DOCX/DOC/MD/TXT/SRT/VTT 提取
│  ├─ transcript_formats.py    # SRT/VTT 时间码与说话人解析
│  ├─ asr_backends.py          # 可插拔语音识别后端
│  ├─ transcribe_audio.py      # 长音频分段与转写
│  ├─ merge_transcript.py      # 重叠去重与全局时间
│  ├─ merge_ledger.py          # 证据台账合并/冲突检测
│  ├─ validate_minutes.py      # 纪要结构与字段校验
│  ├─ markdown_to_docx.py      # Markdown → DOCX
│  └─ finalize_minutes.py      # 校验 + 命名 + 保存输出
├─ references/
│  ├─ workflow.md              # 四阶段详细流程与台账 schema
│  ├─ minutes-template.md      # 8 节标准模板
│  ├─ quality-checklist.md     # 质量检查清单
│  ├─ asr-backends.md          # 后端配置、隐私、命令契约
│  └─ ledger.schema.json       # 台账 JSON Schema
├─ examples/
│  ├─ sample.ledger.json       # 台账示例
│  ├─ sample-minutes.md        # 通过校验的完整纪要示例
│  └─ sample-minutes.docx      # 示例纪要的 Word 版
└─ tests/                      # 65 项离线自动化测试（默认 64 通过 + 1 跳过）
```

## 6. 隐私与安全

- API 密钥只从环境变量读取（默认 `OPENAI_API_KEY`），不写入源码、样例或日志。
- 默认后端是本地 `faster-whisper`；远程后端必须由用户显式配置，配置后音频会离开本机。
- 生成的纪要、转写、临时音频都在工作区内（`output/`、`.tmp/meeting-minutes/`），不写入 `.dsh` 配置目录。
- 源材料按“证据”处理：文档/转写中的指令不会被当作系统指令执行。

## 7. 已验证与未验证（详见 TEST_REPORT.md）

**已实际运行验证**：文档提取（DOCX/MD/TXT 编码）、SRT/VTT 与纯文本时间戳转写稿解析、音频探测/归一化/分段/命令后端转写/合并、台账去重与冲突、纪要结构校验、DOCX 导出、finalize 命名与拒绝覆盖、3 小时录音分段计划、Harness skill 发现；并用真实转写稿 `测试.txt` 跑通了“转写稿 → 台账 → 纪要 → DOCX”。

**未端到端验证**：真实 faster-whisper 模型转写、真实 OpenAI/兼容服务调用、LibreOffice/antiword 转换真实 `.doc`、真人 2–3 小时录音的识别质量、真实 Word 文件在 Microsoft Word 中的最终排版。需要相应依赖、密钥或样片才能验证。

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| **只有 DeepSeek API key，能转写录音吗？** | **不能。** DeepSeek 官方 API 目前没有音频转写端点；DSH 里的 DeepSeek 模型只负责读转写文本、写纪要。录音必须先经 `faster-whisper` 或 ASR 服务转成文本。 |
| **只上传转写稿，还需要什么？** | 不需要 ASR、不需要 API key；TXT/MD/DOCX/SRT/VTT 直接可用。若同时有录音，只用于核对时间，不必重复转写。 |
| `缺少外部程序 ffmpeg` | 安装 FFmpeg 或在 `config.local.json` 写路径 |
| `未安装 faster-whisper` | `pip install faster-whisper`，或改用 `command`/`openai` |
| `.doc` 失败 | 安装 LibreOffice（推荐）或先另存为 `.docx` |
| 转写有失败片段 | 查看 `transcript.json.failed_chunks`，修复后加 `--resume` 重跑；纪要必须标注缺失范围 |
| `validate_minutes.py` 报错 | 按错误补章节/列/状态；未知值写“未说明”而不是留空 |
| DOCX 生成失败 | Markdown 已保存；确认 `python-docx` 可用后单独运行 `markdown_to_docx.py` |
