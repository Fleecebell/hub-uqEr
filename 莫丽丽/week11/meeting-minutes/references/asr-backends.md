# 语音识别后端配置与说明

`transcribe_audio.py` 把“长音频分段”和“语音识别”解耦：无论用哪个后端，都会先归一化为单声道 16 kHz MP3，再按后端限制切成带重叠的片段，逐段识别，记录全局时间戳与失败原因。

## 1. 后端对比

| 后端 | 是否需要联网 | 数据是否离开本机 | 时间戳 | 说话人区分 | 单请求上限 | 适用场景 |
|---|---|---|---|---|---|---|
| `faster-whisper` | 首次下载模型时需要 | 否（模型可离线） | 有 | 否 | 无（受内存限制） | 隐私敏感、可长期使用、有 GPU 更好 |
| `openai` | 是 | 是，音频会上传到配置的服务商 | 有（取决于模型） | 可选（`--diarize`） | 默认 24 MB（可配置） | 已有 API、追求省事 |
| `command` | 由你的命令决定 | 由你的命令决定 | 取决于输出 | 取决于输出 | 取决于你的服务 | 内网服务、其他厂商、自定义本地引擎 |

> **关于 DeepSeek API**：DeepSeek 官方 API 当前提供 Chat Completions、Responses、FIM、Files、Search 等文本接口，**没有音频转写端点**（参见 [API Reference](https://api-docs.deepseek.com/api/create-chat-completion)）。DSH 中的 DeepSeek 模型负责阅读转写文本并撰写纪要，不能替代语音识别。只配置 DeepSeek API key 不会把录音变成文字。

> 不要假设 DeepSeek 的文本对话模型或任意“OpenAI 兼容聊天接口”能转写音频。必须显式配置一个真正支持音频转写的后端或命令。

## 2. 配置优先级

命令行参数 > 环境变量 > `config.local.json` > 默认值。

`config.local.json` 放在 skill 根目录（与 `SKILL.md` 同级），**不要提交密钥**。可从 `config.example.json` 复制：

```powershell
Copy-Item config.example.json config.local.json
```

本机工具路径示例（Windows）：

```json
{
  "tools": {
    "ffmpeg": "C:/ffmpeg/bin/ffmpeg.exe",
    "ffprobe": "C:/ffmpeg/bin/ffprobe.exe",
    "soffice": "C:/Program Files/LibreOffice/program/soffice.exe"
  },
  "asr": {
    "backend": "faster-whisper",
    "language": null,
    "chunk_seconds": 900,
    "overlap_seconds": 5,
    "retries": 2
  }
}
```

`tools` 也可以完全省略，改用环境变量 `MEETING_MINUTES_FFMPEG`、`MEETING_MINUTES_FFPROBE`、`MEETING_MINUTES_SOFFICE`，或把目录加入 `MEETING_MINUTES_TOOL_DIRS`（多个目录用 `;` 分隔）与 `PATH`。

## 3. 本地 faster-whisper（推荐默认）

```powershell
python -m pip install faster-whisper
```

```json
{
  "asr": {
    "backend": "faster-whisper",
    "faster_whisper": {
      "model": "large-v3",
      "device": "auto",
      "compute_type": "auto",
      "beam_size": 5,
      "vad_filter": true
    }
  }
}
```

- 模型首次运行会下载到 Hugging Face 缓存；离线环境请提前下载，并把 `model` 指向本地模型目录。
- CPU 机器建议 `model: "small"` 或 `"medium"`、`compute_type: "int8"`；有 NVIDIA GPU 时 `device: "cuda"`、`compute_type: "float16"`。
- 该后端不做说话人区分；纪要里不要编造说话人。
- 2–3 小时录音会分成多个 15 分钟片段依次识别，不会一次性塞进模型。

## 4. 远程 OpenAI 兼容转写

```powershell
python -m pip install openai
$env:OPENAI_API_KEY = "<在你的终端设置，不要写进文件>"
```

```json
{
  "asr": {
    "backend": "openai",
    "openai": {
      "model": "whisper-1",
      "diarize_model": "gpt-4o-transcribe-diarize",
      "api_key_env": "OPENAI_API_KEY",
      "base_url": null,
      "max_upload_mb": 24,
      "timeout_seconds": 900
    }
  }
}
```

- 密钥只从环境变量读取；脚本不会打印、记录或写入配置文件。
- 使用第三方兼容服务时设置 `base_url`，并确认其**确实支持音频转写接口**，而不只是聊天接口。
- `--diarize` 会请求说话人区分；返回标签会加上片段前缀（如 `chunk_002:A`），不能当作真实姓名。
- 上传即代表音频离开本机。默认不启用远程后端；只有你显式配置 `openai` 并设置密钥后才会联网。

## 5. 自定义 command 后端（内网/其他厂商）

在配置里写命令模板（推荐数组形式，避免 Windows 引号问题）：

```json
{
  "asr": {
    "backend": "command",
    "command": {
      "argv": [
        "C:/Python312/python.exe",
        "C:/tools/my_asr.py",
        "{audio}",
        "{output}"
      ],
      "timeout_seconds": 3600
    }
  }
}
```

也可用命令行临时指定：

```powershell
.\scripts\run.cmd scripts\transcribe_audio.py "会议.m4a" --backend command `
  --command-template '"C:\Python312\python.exe" "C:\tools\my_asr.py" {audio} {output}'
```

占位符：`{audio}`（必填，片段 MP3 路径）、`{output}`（建议，输出 JSON 路径）、`{start}`、`{end}`、`{chunk_id}`、`{language}`。

命令约定：

- 退出码 0 表示成功；非 0 会被记录为该片段失败（并重试）。
- 若提供 `{output}`，脚本读取该文件；否则读取 stdout。
- 输出可以是纯文本（整段文本，无时间戳），也可以是：

```json
{
  "text": "整段文本",
  "language": "zh",
  "segments": [
    {"start": 0.0, "end": 3.2, "text": "大家好", "speaker": "A"}
  ],
  "warnings": ["说话人 A 身份未确认"]
}
```

- `segments[].start/end` 使用**片段内相对秒数**，脚本会自动加上片段在原始录音中的偏移。
- `speaker` 可省略；提供时脚本会加片段前缀。
- 不支持 `--diarize` 参数；需要说话人时让命令自己在 `segments` 里返回。

## 6. 分段、失败与恢复

- 归一化：`ffmpeg -vn -ac 1 -ar 16000 -b:a 64k`。
- 自动分段：远程后端按“上传上限 × 0.85 / 实际码率”计算片段时长，并受 `--max-chunk-seconds`（默认 1800 秒）限制；本地后端默认 900 秒。
- 边界重叠：默认 5 秒，合并时由 `merge_transcript.py` 去除重复。
- 每个片段立即写入 `chunks/chunk_XXX.json`，包含状态、全局起止时间、警告、错误。
- 某段失败不会中断整体；`transcript.json` 中 `complete=false`，`failed_chunks` 列出时间范围与原因，退出码 3。
- `--resume` 复用已成功片段，适合 3 小时录音中断后续跑。
- `--plan-only` 只做探测、归一化和分段计划，不调用识别后端，可用来先确认分段是否合理。

## 7. 环境变量一览

| 变量 | 作用 |
|---|---|
| `MEETING_MINUTES_FFMPEG` / `MEETING_MINUTES_FFPROBE` | 指定 FFmpeg 路径 |
| `MEETING_MINUTES_SOFFICE` | 指定 LibreOffice 路径（旧版 .doc 转换） |
| `MEETING_MINUTES_TOOL_DIRS` | 额外搜索目录，`;` 分隔 |
| `MEETING_MINUTES_ASR_BACKEND` | 覆盖后端选择：`faster-whisper` / `openai` / `command` |
| `MEETING_MINUTES_WORKSPACE` | 覆盖工作区（默认从 skill 位置推断） |
| `MEETING_MINUTES_SCRATCH` | 覆盖临时目录根（默认 `<工作区>/.tmp`） |
| `OPENAI_API_KEY` | 远程转写密钥（或配置 `asr.openai.api_key_env` 指定其他变量名） |
| `OPENAI_BASE_URL` | 远程兼容服务地址（也可写在配置里） |

## 8. 没有可用后端时

`transcribe_audio.py` 会以退出码 2 结束，并说明缺什么（缺包、缺密钥、缺命令）。此时：

- 不要声称音频已转写；
- 继续处理 DOCX/MD/TXT 等其他材料；
- 在最终纪要中明确“未转写录音”，并列出补充配置方法。
