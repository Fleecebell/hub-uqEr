---
name: meeting-minutes
description: 把会议录音（MP3/M4A/WAV 等）与 DOCX/DOC/MD/TXT 材料整理成有证据、可追溯的标准会议纪要，含决策记录、行动项、Parking Lot、风险与来源位置。支持 2–3 小时长录音的分段转写、合并与多材料联合分析；用户要求会议纪要、会议总结、行动项或决策记录时使用。
whenToUse: 用户提供会议录音或会议文档并要求生成会议纪要/会议总结/行动项/决策记录，或要求把录音、议程、参会名单等多份会议材料合并分析并输出 Markdown 或 Word。
user-invocable: true
disable-model-invocation: false
---

# 会议纪要（meeting-minutes）

本 skill 的脚本负责文件解析、音频分段与语音识别，模型负责证据提取与写作。输入可以是录音，也可以直接是转写稿（TXT/MD/DOCX/SRT/VTT）。**不要只读本文件就声称已处理音频**：先实际运行脚本并检查退出码与产物。

## 0. 路径与依赖

- Skill 根目录 = 本文件所在目录；`scripts/`、`references/` 都相对此目录解析，不要写死绝对路径。
- 默认输出 `<工作区>/output`，中间产物 `<工作区>/.tmp/meeting-minutes`。工作区由 skill 位置推断（`<工作区>/.dsh/skills/meeting-minutes`），也可用 `MEETING_MINUTES_WORKSPACE` 覆盖。
- 在 skill 根目录执行命令；`scripts\run.cmd` 会自动定位 DSH 内置 Python（也可用 `MEETING_MINUTES_PYTHON` 指定）。先检查：`.\scripts\run.cmd -c "import docx"`。
- FFmpeg/ffprobe、LibreOffice、语音识别后端：见 `references/asr-backends.md`。缺依赖时明确报告，不要伪装成功。

## 1. 预处理与转写

1. 运行：
   ```powershell
   .\scripts\run.cmd scripts\prepare_inputs.py "<文件或目录1>" "<文件或目录2>" --language zh
   ```
   读取 `.tmp/meeting-minutes/manifest.json` 与 `sources.md`。只有 `status=ok` 的文档可引用；`failed` 的文件必须报告原因，不得当作已读。
2. 如果已经有转写稿（TXT/MD/DOCX/SRT/VTT）：直接使用 `sources.md` 中的内容，**不要再转写录音**。SRT/VTT 会保留 `HH:MM:SS` 时间码；TXT 若是“序号/说话人/时间/文本”格式也会自动识别并保留时间码。录音若同时提供，只用于核对时间或发言人，不重复上传。
3. 只有在没有转写稿时，才对每个音频运行 manifest 里的 `suggested_command`（即 `transcribe_audio.py`，命令中已使用可用的 Python 绝对路径），再运行：
   ```powershell
   .\scripts\run.cmd scripts\merge_transcript.py "<transcript.json>"
   ```
   检查 `transcript.json` 的 `complete` 与 `failed_chunks`；失败片段必须写入纪要的限制说明。
4. 没有可用识别后端（`transcribe_audio.py` 退出码 2）时：报告缺什么，继续处理文档材料，纪要中写“录音未转写”，不得编造发言。
5. 多文件属于同一场会议时联合分析。参会人只写有证据（名单/邀请/明确出席）的人；说话人标签不是姓名。

## 2. 证据台账（长输入必须做）

不要把 2–3 小时转写或长文档一次性塞进上下文。按 `references/workflow.md` 阶段一规则切块，每块输出一个 `*.ledger.json`（schema：`references/ledger.schema.json`，示例：`examples/sample.ledger.json`）。

- 每条决策/行动项必须有来源（`HH:MM:SS` 或 `p12 / 标题`）。
- 建议、假设、问题不得写成决策；未知负责人/截止日期写“未说明”。
- 然后运行：
  ```powershell
  .\scripts\run.cmd scripts\merge_ledger.py --ledger-dir "<ledger目录>"
  ```
  逐条复核 `ledger.merged.json` 的 `conflicts` 与 `notes`；必要时补一个尾部台账块再合并。

## 3. 起草

按 `references/minutes-template.md` 生成 8 个必需章节，草稿写到 `<工作区>/.tmp/meeting-minutes/draft.md`。

- 默认使用会议主要语言：中文会议用中文，源会议为其他语言则用该语言；用户显式指定语言时遵从。
- 章节：会议基本信息、会议摘要、议程与讨论要点、决策记录、行动项、下一步安排、Parking Lot、风险与开放问题。
- 决策表必须含依据、适用范围、相关条件、状态、来源；行动项表必须含七列，状态只能取 `未开始/进行中/已完成/受阻/已取消/未说明`。
- 没有正式议程时标注“根据讨论内容归纳的议题”；来源冲突保留双方说法与出处。

## 4. 校验与交付

1. 校验草稿：
   ```powershell
   .\scripts\run.cmd scripts\validate_minutes.py "..\..\..\.tmp\meeting-minutes\draft.md"
   ```
   必须 0 错误；警告逐条处理或说明。
2. 保存：
   ```powershell
   .\scripts\run.cmd scripts\finalize_minutes.py "..\..\..\.tmp\meeting-minutes\draft.md" --title "<标题>" --date 2026-10-14 --docx
   ```
   日期不确定时省略 `--date`（不得编造）；同名文件需 `--overwrite`。
3. DOCX 失败时 Markdown 已保留：报告失败步骤，不要删除已成功产物。
4. 交付前对照 `references/quality-checklist.md` 自查，重点检查会议最后 20% 的决策与行动项是否覆盖。

## 硬性禁止

- 不编造参会人、姓名、日期、负责人、截止日期、决策或任务状态。
- 不把建议、讨论中的观点、待定事项写成“已确认决策”。
- 不因上下文限制跳过会议后半段；长输入必须分块取证并全局合并。
- 不把说话人标签当作真实姓名；不隐瞒转写失败、低置信度或来源冲突。
- 不把 API 密钥写入代码、配置样例或日志；用户未明确配置远程后端时，不得上传录音到远程服务。
- DeepSeek 文本 API（chat/responses）没有音频转写能力，不能用 `DEEPSEEK_API_KEY` 代替 ASR 后端；录音必须先经 `faster-whisper` 或显式配置的转写服务。

## 文件导航

- `scripts/`：`prepare_inputs.py`、`extract_document.py`、`transcript_formats.py`、`transcribe_audio.py`、`merge_transcript.py`、`merge_ledger.py`、`validate_minutes.py`、`markdown_to_docx.py`、`finalize_minutes.py`
- `references/`：`workflow.md`（四阶段详细流程）、`minutes-template.md`、`quality-checklist.md`、`asr-backends.md`、`ledger.schema.json`
- `README.md` / `TEST_REPORT.md`：安装、调用、已验证与未验证能力
