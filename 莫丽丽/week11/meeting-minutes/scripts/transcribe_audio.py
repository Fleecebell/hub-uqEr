#!/usr/bin/env python3
"""Transcribe long meeting recordings reliably with a pluggable ASR backend.

What it guarantees
------------------
* probes duration/size/streams before doing anything expensive;
* normalizes to mono 16 kHz MP3 and splits into overlapping chunks that stay
  under the backend's per-request ceiling;
* records the global time range of every chunk, per-chunk warnings, and every
  failure (a failed chunk is never silently skipped);
* supports resuming an interrupted 2-3 hour transcription;
* writes ``transcript.json`` (machine readable) and ``transcript.md``
  (human/model readable), plus ``plan.json`` for auditing the segmentation.

Exit codes: 0 all chunks succeeded, 3 partial success, 1 all chunks failed or
fatal error, 2 missing dependency/configuration.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    DEFAULT_WORK_DIR,
    DependencyError,
    cfg_get,
    configure_stdio,
    hms,
    human_bytes,
    load_config,
    now_iso,
    require_tool,
    run_command,
    write_json,
)
from asr_backends import BaseBackend, build_backend, describe_asr  # noqa: E402

DEFAULT_CHUNK_SECONDS = 900
DEFAULT_OVERLAP_SECONDS = 5
DEFAULT_MAX_CHUNK_SECONDS = 1800
TARGET_BITRATE_KBPS = 64


@dataclass
class ChunkPlan:
    chunk_id: str
    index: int
    start: float
    end: float
    core_start: float
    core_end: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "index": self.index,
            "chunk_start_seconds": round(self.start, 3),
            "chunk_end_seconds": round(self.end, 3),
            "core_start_seconds": round(self.core_start, 3),
            "core_end_seconds": round(self.core_end, 3),
            "start_time": hms(self.start),
            "end_time": hms(self.end),
            "core_start_time": hms(self.core_start),
            "core_end_time": hms(self.core_end),
        }


def probe_media(path: Path, ffprobe: str) -> dict[str, Any]:
    proc = run_command(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        timeout=180,
    )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe 输出无法解析：{path.name}") from exc
    fmt = payload.get("format") or {}
    audio_stream = next(
        (s for s in payload.get("streams") or [] if s.get("codec_type") == "audio"), None
    )
    if audio_stream is None:
        raise RuntimeError(
            f"{path.name} 中没有可用的音频流。请确认文件是录音或包含音轨的视频；"
            "若为纯视频/损坏文件，请先转换。"
        )
    duration = None
    for candidate in (fmt.get("duration"), audio_stream.get("duration")):
        try:
            if candidate is not None and float(candidate) > 0:
                duration = float(candidate)
                break
        except (TypeError, ValueError):
            continue
    if duration is None:
        raise RuntimeError(
            f"无法读取 {path.name} 的音频时长（ffprobe 未返回 duration）。"
            "文件可能损坏或格式不受支持；请先用 ffmpeg 重新封装/转换后重试。"
        )
    return {
        "duration_seconds": duration,
        "size_bytes": int(fmt.get("size") or path.stat().st_size),
        "format_name": fmt.get("format_name"),
        "bit_rate": int(fmt["bit_rate"]) if str(fmt.get("bit_rate", "")).isdigit() else None,
        "codec_name": audio_stream.get("codec_name"),
        "sample_rate": int(audio_stream["sample_rate"]) if str(audio_stream.get("sample_rate", "")).isdigit() else None,
        "channels": audio_stream.get("channels"),
    }


def plan_chunks(
    duration: float,
    *,
    chunk_seconds: int,
    overlap: int,
    max_chunk_seconds: int = DEFAULT_MAX_CHUNK_SECONDS,
) -> list[ChunkPlan]:
    """Split the timeline into overlapping chunks with explicit core windows."""
    chunk_seconds = max(60, min(int(chunk_seconds), int(max_chunk_seconds)))
    overlap = max(0, min(int(overlap), chunk_seconds - 1))
    count = max(1, math.ceil(duration / chunk_seconds))
    plans: list[ChunkPlan] = []
    for index in range(count):
        core_start = min(duration, index * chunk_seconds)
        core_end = min(duration, (index + 1) * chunk_seconds)
        start = max(0.0, core_start - (overlap if index else 0))
        end = min(duration, core_end + overlap)
        if core_end <= core_start:
            continue
        plans.append(
            ChunkPlan(
                chunk_id=f"chunk_{index + 1:03d}",
                index=index + 1,
                start=start,
                end=end,
                core_start=core_start,
                core_end=core_end,
            )
        )
    # MP3 encoder padding can add a fraction of a second, producing a tiny final
    # chunk (for example 0.1 s). Absorb it into the previous chunk instead of
    # sending a useless request.
    min_core = 2.0
    if len(plans) >= 2 and (plans[-1].core_end - plans[-1].core_start) < min_core:
        tail = plans.pop()
        plans[-1].core_end = tail.core_end
        plans[-1].end = tail.end
    return plans


def auto_chunk_seconds(
    duration: float,
    normalized_bytes: int,
    backend: BaseBackend,
    config: dict[str, Any],
    max_chunk_seconds: int,
) -> int:
    """Pick a chunk length under both the time cap and the upload ceiling."""
    configured = cfg_get(config, "asr.chunk_seconds")
    if backend.max_chunk_bytes is None:
        base = int(configured or DEFAULT_CHUNK_SECONDS)
        return max(60, min(base, max_chunk_seconds))
    bytes_per_second = normalized_bytes / duration if duration else TARGET_BITRATE_KBPS * 1000 / 8
    # 85% safety margin: MP3 frame overhead and container differences vary slightly.
    safe_seconds = int((backend.max_chunk_bytes * 0.85) / max(bytes_per_second, 1))
    if configured:
        safe_seconds = min(safe_seconds, int(configured))
    return max(60, min(safe_seconds, max_chunk_seconds))


def cut_chunk(ffmpeg: str, normalized: Path, chunk: Path, start: float, duration: float) -> None:
    run_command(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(normalized),
            "-vn", "-ac", "1", "-ar", "16000", "-b:a", f"{TARGET_BITRATE_KBPS}k",
            "-f", "mp3", str(chunk),
        ],
        timeout=1800,
    )
    if not chunk.exists() or chunk.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg 未能生成片段 {chunk.name}（0 字节）。")


def normalize_audio(ffmpeg: str, source: Path, target: Path) -> None:
    run_command(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
            "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000",
            "-b:a", f"{TARGET_BITRATE_KBPS}k", "-f", "mp3", str(target),
        ],
        timeout=7200,
    )
    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError("音频归一化失败：输出文件为空。")


def _global_segments(result: Any, chunk_start: float, chunk_id: str, diarized: bool) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    previous_end = 0.0
    for seg in result.segments or []:
        text = str(seg.text).strip()
        if not text:
            continue
        start = max(previous_end, max(0.0, float(seg.start)))
        end = max(start + 0.01, float(seg.end))
        row: dict[str, Any] = {
            "start": round(chunk_start + start, 3),
            "end": round(chunk_start + end, 3),
            "text": text,
            "local_start": round(start, 3),
            "local_end": round(end, 3),
        }
        if diarized and seg.speaker:
            # Namespace labels per chunk: "A" in two chunks is not the same person.
            row["speaker"] = f"{chunk_id}:{seg.speaker}"
        segments.append(row)
        previous_end = end
    return segments


def _load_cached_chunk(path: Path, plan: ChunkPlan, backend_name: str, language: str | None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return None
    if payload.get("status") != "ok" or payload.get("backend") != backend_name:
        return None
    if abs(float(payload.get("chunk_start_seconds", -1)) - plan.start) > 0.01:
        return None
    if payload.get("language_hint") != (language or ""):
        return None
    return payload


def write_transcript_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        f"# Transcript: {payload['source_name']}",
        "",
        f"- 时长：{payload['duration_hms']}",
        f"- 文件大小：{payload['source_size_human']}",
        f"- 识别后端：{payload['backend']['name']}"
        + (f"（模型 {payload['backend'].get('model')}）" if payload["backend"].get("model") else ""),
        f"- 分段：{len(payload['chunks'])} 段，核心 {payload['chunk_seconds']} 秒 / 重叠 {payload['overlap_seconds']} 秒",
        f"- 完整：{'是' if payload['complete'] else '**否（存在失败片段）**'}",
        "",
        "> 相邻片段有重叠，合并时请用 scripts/merge_transcript.py 去除重复内容。",
        "> 说话人标签是片段内编号，不代表真实姓名。",
        "",
    ]
    for chunk in payload["chunks"]:
        lines.append(
            f"## {chunk['chunk_id']} [{chunk['start_time']}–{chunk['end_time']}] "
            f"（核心 {chunk['core_start_time']}–{chunk['core_end_time']}）"
        )
        lines.append("")
        if chunk["status"] != "ok":
            lines.append(f"> ⚠ 本片段转写失败：{chunk.get('error', '未知错误')}")
            lines.append("")
            continue
        for warning in chunk.get("warnings") or []:
            lines.append(f"> 注意：{warning}")
        if chunk.get("warnings"):
            lines.append("")
        if chunk.get("segments"):
            for seg in chunk["segments"]:
                speaker = f"**{seg['speaker']}**：" if seg.get("speaker") else ""
                lines.append(f"- [{hms(seg['start'])}–{hms(seg['end'])}] {speaker}{seg['text']}")
        else:
            lines.append(chunk.get("text", "").strip() or "（本段未识别到文本）")
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="录音/含音轨的视频文件")
    parser.add_argument("--output-dir", type=Path, default=None, help="默认 .tmp/meeting-minutes/transcript/<文件名>/")
    parser.add_argument("--backend", choices=["faster-whisper", "openai", "command"], default=None)
    parser.add_argument("--command-template", default=None, help="command 后端的命令模板，含 {audio} 等占位符")
    parser.add_argument("--language", default=cfg_get(config, "asr.language") or None, help="语言提示，如 zh / en")
    parser.add_argument("--diarize", action="store_true", help="请求说话人区分（后端支持时）")
    parser.add_argument("--chunk-seconds", type=int, default=None, help="每段核心时长；默认按后端限制自动计算")
    parser.add_argument("--overlap-seconds", type=int, default=int(cfg_get(config, "asr.overlap_seconds", DEFAULT_OVERLAP_SECONDS)))
    parser.add_argument("--max-chunk-seconds", type=int, default=DEFAULT_MAX_CHUNK_SECONDS)
    parser.add_argument("--max-upload-mb", type=float, default=None, help="覆盖后端单次上传上限（MB）")
    parser.add_argument("--resume", action="store_true", help="复用已完成的分段结果")
    parser.add_argument("--plan-only", action="store_true", help="只做探测、归一化和分段计划，不调用识别后端")
    parser.add_argument("--cleanup-chunks", action="store_true", help="成功后删除分段音频，只保留 JSON/Markdown")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    source = args.input.expanduser().resolve()
    if not source.is_file():
        print(f"错误：输入文件不存在：{source}", file=sys.stderr)
        return 2
    outdir = (args.output_dir or DEFAULT_WORK_DIR / "transcript" / source.stem).resolve()
    chunks_dir = outdir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    try:
        ffmpeg = require_tool("ffmpeg", purpose="音频归一化与分段", config=config)
        ffprobe = require_tool("ffprobe", purpose="读取音频时长和格式", config=config)
    except DependencyError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        print("提示：也可以先把录音转换为 WAV 再试；没有 FFmpeg 时无法可靠处理长录音。", file=sys.stderr)
        return 2

    print(f"探测音频：{source}")
    try:
        media = probe_media(source, ffprobe)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(
        f"  {hms(media['duration_seconds'])} / {human_bytes(media['size_bytes'])} / "
        f"{media.get('codec_name') or '未知编码'} / {media.get('channels') or '?'} 声道"
    )

    try:
        backend = build_backend(args.backend, config=config, command_template=args.command_template)
    except DependencyError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    if args.max_upload_mb and backend.max_chunk_bytes is not None:
        backend.max_chunk_bytes = int(args.max_upload_mb * 1024 * 1024)

    available, message = backend.availability()
    if not available and not args.plan_only:
        print(f"错误：语音识别后端不可用：{message}", file=sys.stderr)
        print(
            "说明：本技能不会假装转写成功。请安装本地 faster-whisper、配置远程服务，或改用 "
            "--backend command 指定你自己的转写命令；其他文档类输入仍可继续处理。",
            file=sys.stderr,
        )
        return 2
    if args.plan_only:
        print(f"分段计划模式：后端 {backend.name}（{message}）")

    normalized = outdir / "normalized_mono_16k_64k.mp3"
    reusable = args.resume and normalized.exists() and normalized.stat().st_size > 0
    if reusable:
        try:
            existing_duration = probe_media(normalized, ffprobe)["duration_seconds"]
            if abs(existing_duration - media["duration_seconds"]) > max(2.0, media["duration_seconds"] * 0.01):
                reusable = False
        except Exception:
            reusable = False
    if not reusable:
        print("归一化音频（单声道 16 kHz MP3）…")
        try:
            normalize_audio(ffmpeg, source, normalized)
        except Exception as exc:
            print(f"错误：音频归一化失败：{exc}", file=sys.stderr)
            return 2
    else:
        print("复用已归一化的音频。")
    normalized_size = normalized.stat().st_size
    duration = probe_media(normalized, ffprobe)["duration_seconds"]

    if args.chunk_seconds:
        chunk_seconds = max(60, min(args.chunk_seconds, args.max_chunk_seconds))
    else:
        chunk_seconds = auto_chunk_seconds(duration, normalized_size, backend, config, args.max_chunk_seconds)
    overlap = max(0, min(args.overlap_seconds, chunk_seconds - 1))
    plans = plan_chunks(duration, chunk_seconds=chunk_seconds, overlap=overlap, max_chunk_seconds=args.max_chunk_seconds)
    if not plans:
        print("错误：无法生成任何分段；音频时长可能为 0。", file=sys.stderr)
        return 1

    plan_payload = {
        "source_file": str(source),
        "duration_seconds": round(duration, 3),
        "duration_hms": hms(duration),
        "normalized_audio": str(normalized),
        "normalized_bytes": normalized_size,
        "backend": backend.name,
        "max_chunk_bytes": backend.max_chunk_bytes,
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap,
        "chunk_count": len(plans),
        "chunks": [plan.to_dict() for plan in plans],
    }
    write_json(outdir / "plan.json", plan_payload)
    print(
        f"分段计划：{len(plans)} 段 × {chunk_seconds} 秒（重叠 {overlap} 秒），"
        f"归一化后 {human_bytes(normalized_size)}，单段上限 "
        f"{human_bytes(backend.max_chunk_bytes) if backend.max_chunk_bytes else '无（本地）'}"
    )
    for plan in plans[:3]:
        print(f"  {plan.chunk_id}: {hms(plan.start)}–{hms(plan.end)}（核心 {hms(plan.core_start)}–{hms(plan.core_end)}）")
    if len(plans) > 3:
        print(f"  … 共 {len(plans)} 段，详见 {outdir / 'plan.json'}")

    if args.plan_only:
        print("已完成分段计划，未调用语音识别后端。")
        return 0

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    retries = int(cfg_get(config, "asr.retries", 2))
    total = len(plans)

    for plan in plans:
        chunk_audio = chunks_dir / f"{plan.chunk_id}.mp3"
        chunk_json = chunks_dir / f"{plan.chunk_id}.json"
        if args.resume:
            cached = _load_cached_chunk(chunk_json, plan, backend.name, args.language)
            if cached:
                print(f"[{plan.index}/{total}] {plan.chunk_id} 复用已完成结果")
                results.append(cached)
                continue

        record: dict[str, Any] = {
            **plan.to_dict(),
            "status": "pending",
            "backend": backend.name,
            "language_hint": args.language or "",
            "diarized": bool(args.diarize),
            "warnings": [],
            "segments": [],
            "text": "",
        }
        try:
            cut_chunk(ffmpeg, normalized, chunk_audio, plan.start, plan.end - plan.start)
            size = chunk_audio.stat().st_size
            record["audio_bytes"] = size
            if backend.max_chunk_bytes and size >= backend.max_chunk_bytes:
                raise RuntimeError(
                    f"片段大小 {human_bytes(size)} 超过后端上限 {human_bytes(backend.max_chunk_bytes)}；"
                    "请用更小的 --chunk-seconds 重新运行。"
                )
            print(
                f"[{plan.index}/{total}] {plan.chunk_id} {hms(plan.start)}–{hms(plan.end)} "
                f"({human_bytes(size)})…",
                flush=True,
            )
            last_error: Exception | None = None
            result = None
            for attempt in range(1, retries + 2):
                try:
                    result = backend.transcribe(chunk_audio, language=args.language, diarize=args.diarize)
                    break
                except Exception as exc:
                    last_error = exc
                    record["warnings"].append(f"第 {attempt} 次尝试失败：{exc}")
                    if attempt <= retries:
                        print(f"    重试（{attempt}/{retries}）：{exc}", file=sys.stderr)
            if result is None:
                raise RuntimeError(f"重试 {retries} 次后仍失败：{last_error}")
            segments = _global_segments(result, plan.start, plan.chunk_id, args.diarize)
            full_text = (result.text or "").strip() or " ".join(seg["text"] for seg in segments).strip()
            record.update(
                {
                    "status": "ok",
                    "text": full_text,
                    "segments": segments,
                    "language": result.language,
                    "warnings": record["warnings"] + list(result.warnings or []),
                }
            )
            if not segments and not record["text"]:
                record["warnings"].append("本段没有识别到任何文本（可能是静音或音频质量问题）")
            print(f"    完成：{len(record['text'])} 字符 / {len(segments)} 个时间片段")
        except Exception as exc:
            record.update({"status": "failed", "error": str(exc)})
            failures.append(
                {
                    "chunk_id": plan.chunk_id,
                    "time_range": f"{hms(plan.start)}-{hms(plan.end)}",
                    "error": str(exc),
                }
            )
            print(f"    失败：{exc}", file=sys.stderr)
        finally:
            write_json(chunk_json, record)
        results.append(record)

    complete = not failures
    backend_info: dict[str, Any] = {"name": backend.name, "command_configured": backend.name == "command"}
    if backend.name == "openai":
        backend_info["model"] = backend.diarize_model if args.diarize else backend.model
    elif backend.name == "faster-whisper":
        backend_info["model"] = backend.model_name
    payload = {
        "schema_version": 1,
        "source_file": str(source),
        "source_name": source.name,
        "source_size_bytes": media["size_bytes"],
        "source_size_human": human_bytes(media["size_bytes"]),
        "media": media,
        "normalized_audio": str(normalized),
        "duration_seconds": round(duration, 3),
        "duration_hms": hms(duration),
        "backend": backend_info,
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap,
        "diarization_requested": bool(args.diarize),
        "complete": complete,
        "created_at": now_iso(),
        "chunks": results,
        "failed_chunks": failures,
        "warnings": [
            "相邻片段有重叠；生成纪要前请运行 scripts/merge_transcript.py 去除重复内容。",
            "说话人标签仅在片段内有效，不能直接当作真实参会人姓名。",
            "低置信度的人名、日期、数字、决策和负责人需要人工复核。",
        ],
    }
    write_json(outdir / "transcript.json", payload)
    write_transcript_markdown(payload, outdir / "transcript.md")

    if args.cleanup_chunks and complete:
        for leftover in chunks_dir.glob("chunk_*.mp3"):
            leftover.unlink(missing_ok=True)

    ok_count = sum(1 for item in results if item.get("status") == "ok")
    print(f"转写完成：{ok_count}/{total} 段成功")
    print(f"  JSON：{outdir / 'transcript.json'}")
    print(f"  Markdown：{outdir / 'transcript.md'}")
    if failures:
        print(
            f"警告：{len(failures)} 个片段失败，transcript.json 中 complete=false；"
            "失败片段已记录，未静默跳过。请检查音频质量或后端配置后，用 --resume 重试。",
            file=sys.stderr,
        )
        print("下一步：python scripts/merge_transcript.py " f'"{outdir / "transcript.json"}"', file=sys.stderr)
        return 1 if ok_count == 0 else 3
    print("下一步：python scripts/merge_transcript.py " f'"{outdir / "transcript.json"}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
