# 长会议处理工作流（给 Agent 的执行手册）

本文件是 `SKILL.md` 的详细展开。只有在需要处理长音频、多来源材料或证据台账时才读取；短会议可以直接按 `SKILL.md` 执行。

## 0. 阶段总览

| 阶段 | 输入 | 动作 | 产物 |
|---|---|---|---|
| 0 预处理 | 任意会议文件 | `prepare_inputs.py`；音频再跑 `transcribe_audio.py` + `merge_transcript.py` | `manifest.json`、`sources.md`、`transcript.json`、`merged.json` |
| 1 分段取证 | 长转写/长文档 | 按时间窗口/章节切块，每块提取证据台账 | `ledgers/<id>.ledger.json` |
| 2 全局合并 | 所有台账 | `merge_ledger.py` 去重、统一、解决状态更新与冲突 | `ledger.merged.json/.md` |
| 3 起草纪要 | 合并台账 + 模板 | 生成完整 8 节纪要 | `draft.md` |
| 4 质检与输出 | 草稿 + 原始材料 | `validate_minutes.py`、覆盖抽查、`finalize_minutes.py` | `output/会议纪要_*.md/.docx` |

**不能跳过阶段 1–2 直接对整段 3 小时转写做摘要**：上下文会截断，且后半段决策最容易丢失。

## 1. 预处理与转写

```powershell
.\scripts\run.cmd scripts\prepare_inputs.py "录音.m4a" "议程.docx" "参会名单.txt" --language zh
```

- 读取 `manifest.json` 的 `sources[].status`：只有 `ok` 的文档、`complete=true` 的转写才能被引用。
- 如果已有转写稿（TXT/MD/DOCX/SRT/VTT）：`prepare_inputs.py` 已直接提取；SRT/VTT 保留 `HH:MM:SS` 时间码。此时跳过 `transcribe_audio.py` 与 `merge_transcript.py`，录音只用于核对。
- 音频按 `sources.md` 里的 `suggested_command` 运行 `transcribe_audio.py`。长音频自动分段，无需手动切。
- 转写产生 `transcript.json`（每段全局时间、警告、失败记录）和 `transcript.md`。
- 随后合并去重：

```powershell
.\scripts\run.cmd scripts\merge_transcript.py "work/transcript/录音/transcript.json"
```

产物 `merged.json` 的 `segments` 是带全局时间戳的最终转写。`transcript.json` 中每个片段的 `segments[].start/end` 已经是**原始录音的全局秒数**（不是片段内相对时间）；`failed_chunks` 非空时，最终纪要必须标注缺失片段。

**多个音频**：分别转写、分别合并；只有在有证据表明它们属于同一场会议时才跨文件合并分析，并在纪要中说明依据。不要默认把多个录音拼成一场会。

## 2. 阶段一：分段取证（证据台账）

### 2.1 切分规则

| 内容 | 切分方式 | 建议大小 |
|---|---|---|
| 转写 | 按时间顺序，每 20–30 分钟或每 8k–15k 字符一块 | 覆盖全部分段，不遗漏最后一块 |
| SRT/VTT 转写稿 | 保留原始时间码，按时间窗口切块 | 引用时直接写 `HH:MM:SS` |
| 文档 | 按一级/二级标题或每 8k–15k 字符 | 表格与标题不拆开 |
| 议程/名单 | 通常很小，可整份作为独立证据 | — |

每块必须有稳定 ID（如 `S1-00:00:00-00:30:00`、`DOC-agenda-1`），后面所有引用都用它。

### 2.2 台账 JSON 结构

每个块输出一个 `*.ledger.json`（完整示例见 `../examples/sample.ledger.json`，机器可读 schema 见 `ledger.schema.json`）：

```json
{
  "segment_id": "S1-00:00:00-00:30:00",
  "source": "录音.m4a",
  "time_range": {"start": "00:00:00", "end": "00:30:00"},
  "topics": [
    {"name": "议题名称", "summary": "讨论内容与关键数据", "evidence": "00:12:30"}
  ],
  "decisions": [
    {"text": "明确决定", "rationale": "依据", "scope": "适用范围",
     "conditions": "生效条件", "status": "已确认", "source": "00:18:20"}
  ],
  "actions": [
    {"action": "动词开头的具体任务与交付物", "owner": "姓名或未说明",
     "due": "YYYY-MM-DD 或未说明", "status": "未开始",
     "dependencies": "依赖/阻塞或空", "source": "00:20:10"}
  ],
  "parking_lot": [
    {"topic": "未决事项", "reason": "暂缓原因", "owner": "未说明",
     "revisit": "重新讨论条件", "source": "00:25:00"}
  ],
  "risks": ["风险或依赖"],
  "open_questions": ["开放问题"],
  "warnings": ["低置信度人名：张？强", "说话人 B 身份不确定"]
}
```

字段规则：

- `decisions[].status` 只能是 `已确认 / 待确认 / 已否决 / 已推迟`。**没有明确同意就只能写 `待确认`**。
- `actions[].status` 只能是 `未开始 / 进行中 / 已完成 / 受阻 / 已取消 / 未说明`。
- 没听到负责人/截止日期就写 `未说明`，不要留空、不要猜。
- `source` 写全局时间戳或文档位置（`p12 / 3.2 预算`）。
- `warnings` 记录转写低置信度、无法辨认的人名数字、说话人标签不可靠等。

### 2.3 阶段一提示词（逐块执行）

```text
你是会议证据提取器。输入是同一场会议的一个片段（附块 ID 与时间范围）。
只提取输入中明确出现的信息，不补充常识、不推测、不美化。

输出严格 JSON（schema 见 references/ledger.schema.json）：
- segment_id：使用给定块 ID
- topics：本块讨论的议题、关键数据、理由、分歧、限制
- decisions：只有明确同意/批准/拍板/结论才可 status=已确认；建议/假设/问题不进入 decisions，必要时放 open_questions
- actions：可验收的后续任务；负责人/截止日期缺失写“未说明”，不要编造
- parking_lot：本块明确延期、未解决、需补充信息或超范围的事项
- risks / open_questions / warnings
每条决策与行动项的 source 必须写本块内的时间戳（HH:MM:SS）或文档位置。
若本块是静音、寒暄或无实质内容，返回空数组并在 warnings 说明，不要编造议题。
```

### 2.4 文档块

文档块同样输出台账，但 `source` 用段落/标题位置，如 `p12 / 3.2 预算`。表格中的数字要保留单位。文档里的“待定/建议”同样不得升级为决策。

## 3. 阶段二：合并与核对

```powershell
.\scripts\run.cmd scripts\merge_ledger.py --ledger-dir work/ledgers --output work/ledger.merged.json
```

脚本自动完成：

- 按时间排序输入片段；
- 合并重复行动项/决策/待议事项（文本相似度阈值默认 0.88）；
- 合并来源列表；
- 对行动项状态按时间采用较晚记录，并写入 `notes`（如“进行中 → 已完成”）；
- 对负责人、截止日期、决策状态的矛盾，写入 `conflicts`，值标记为“冲突，待确认”，不擅自选择。

合并后**人工（模型）必须复核**：

1. 逐条看 `conflicts`，在最终纪要中保留冲突与双方出处。
2. 检查是否有“同一任务不同负责人/截止日期”被拆成两条；必要时手工在台账中补充后重跑。
3. 检查议题是否被重复切分；合并同名议题，保留时间顺序。
4. 对照转写尾部：最后 15–20 分钟的决策/行动项是否都在台账中。没有就补一个尾部台账块再合并。
5. 核对状态更新：例如先“进行中”后“已完成”，最终纪要应写“已完成”并注明依据时间。

## 4. 阶段三：起草纪要

读取 `minutes-template.md`，用合并台账填充。规则：

- 使用会议主要语言。中文会议用中文；源会议主要为英文则用英文；用户显式指定语言时遵从用户，并保留关键专有名词原文。
- 八个章节齐全，表格列不可删。
- 每条决策/行动项尽量带 `来源`（时间戳或文档位置）。
- 没有正式议程时，第 3 节明确写“根据讨论内容归纳的议题”，每个议题标“（归纳）”。
- “下周五/月底”等相对日期：只有能从会议日期或文档明确推算出具体日期时才换算，并在来源中注明“由 X 推算”；否则写“待确认”。
- 参会人只写有证据的人（名单、邀请、明确出席）；说话人标签不是姓名。
- 摘要 2–5 句，不写没有依据的评价。
- 原文冲突（两个日期、两个负责人、两个数字）保留两种说法并注明出处，不要择一。

把草稿写到工作目录（如 `.tmp/meeting-minutes/draft.md`），不要直接写 `output/`。

## 5. 阶段四：质检与输出

1. 机器校验：

```powershell
.\scripts\run.cmd scripts\validate_minutes.py ".tmp/meeting-minutes/draft.md"
```

   出现错误必须修正；警告逐条判断（例如来源缺失、归纳议题未标注）。

2. 覆盖抽查：重新打开 `merged.md` 的开头、中间、结尾各一段，确认：
   - 每个主要议题都有对应章节；
   - 最后 20% 的决策/行动项已收录；
   - 没有被写成决策的建议；
   - 失败片段/低置信度内容已标注。

3. 保存：

```powershell
.\scripts\run.cmd scripts\finalize_minutes.py ".tmp/meeting-minutes/draft.md" `
  --title "季度产品评审" --date 2026-10-14 --docx
```

   - 日期不确定时省略 `--date`，脚本不会编造；
   - 默认保存到 `output/`；
   - 已存在同名文件时加 `--overwrite`；
   - DOCX 失败时 Markdown 仍保留，退出码 3。

## 6. 多来源冲突处理

常见冲突与处理：

| 冲突 | 处理 |
|---|---|
| 录音说 3 月 5 日，议程写 3 月 6 日 | 两个日期都列出，标注来源，日期字段写“存在冲突（见风险）”，不要选一个 |
| 主持人不同 | 列出两个来源，标“待确认” |
| 同一行动项两个负责人 | 合并为一条，负责人写“A / B（冲突，待确认）”，冲突来源写清 |
| 参会名单有 A，但录音未出现 A | 可以列入参会人，但注明“依据名单”；不要声称 A 发言 |
| 文档是上一版，录音更新了结论 | 以录音中明确的最终结论为准，并注明“文档为旧版” |
| 说话人标签跨段 | 不能跨段合并为同一人；身份未确认时用 `说话人1（待确认）` |

所有冲突都要进入第 8 节“未解决的冲突”或对应字段，并说明出处。

## 7. 上下文与质量红线

- 单块台账不要超过约 15k 字符；超长就继续切。
- 不要用“前一块摘要”代替原始块——摘要会丢数字和条件。
- 不要因为后半段长就省略；最后 20% 必须单独取证。
- 转写失败/未转写的内容不能出现在纪要的事实陈述里。
- 不编造姓名、日期、负责人、截止日期、决策或状态。
- 不把说话人标签当姓名，不把建议当决策，不把待定当已定。
