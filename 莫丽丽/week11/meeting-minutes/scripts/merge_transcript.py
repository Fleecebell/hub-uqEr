#!/usr/bin/env python3
"""Merge overlapping transcript chunks into one global, de-duplicated transcript.

Input: one or more ``transcript.json`` files produced by ``transcribe_audio.py``.
Output: ``merged.json`` (global segments with chunk provenance) and
``merged.md`` (timestamped text for the analysis stage).

The merger keeps the *core* window of every chunk, removes boundary duplicates
(segment-level for timestamped backends, character-level for text-only ones),
and never hides failed chunks.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    configure_stdio,
    hms,
    write_json,
)


def normalize_text(value: str) -> str:
    # NFC keeps Chinese punctuation intact; NFKC would turn “，” into “,”.
    text = unicodedata.normalize("NFC", value or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def trim_overlap(previous: str, current: str, *, min_chars: int = 6, max_chars: int = 1200) -> tuple[str, int]:
    """Remove the longest suffix/prefix duplication between two texts."""
    if not previous or not current:
        return current, 0
    a = previous.rstrip()
    b = current.lstrip()
    limit = min(len(a), len(b), max_chars)
    for length in range(limit, min_chars - 1, -1):
        left = a[-length:]
        right = b[:length]
        if left != right:
            continue
        # Do not cut in the middle of an ASCII word.
        if length < len(b):
            after = b[length]
            if after.isascii() and after.isalnum():
                continue
        return b[length:].lstrip(), length
    return b, 0


def _segment_key(text: str) -> str:
    text = normalize_text(text).lower()
    return re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\-—…]+", "", text)


def merge_source(payload: dict[str, Any], *, trim: bool = True) -> dict[str, Any]:
    source_name = payload.get("source_name") or Path(str(payload.get("source_file", "audio"))).name
    chunks = sorted(
        payload.get("chunks") or [],
        key=lambda item: float(item.get("chunk_start_seconds", 0)),
    )
    merged_segments: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = list(payload.get("failed_chunks") or [])
    seen_failed = {str(item.get("chunk_id")) for item in failed if isinstance(item, dict)}
    warnings: list[str] = list(payload.get("warnings") or [])
    removed_chars = 0
    last_text = ""
    previous_global_end = -1.0
    chunk_summaries: list[dict[str, Any]] = []

    for order, chunk in enumerate(chunks):
        chunk_id = chunk.get("chunk_id", f"chunk_{order + 1:03d}")
        status = chunk.get("status")
        core_start = float(chunk.get("core_start_seconds", chunk.get("chunk_start_seconds", 0)))
        core_end = float(chunk.get("core_end_seconds", chunk.get("chunk_end_seconds", 0)))
        if status != "ok":
            if chunk_id not in seen_failed:
                failed.append(
                    {
                        "chunk_id": chunk_id,
                        "time_range": f"{chunk.get('start_time', '?')}-{chunk.get('end_time', '?')}",
                        "error": chunk.get("error", "该片段未成功转写"),
                    }
                )
                seen_failed.add(chunk_id)
            continue

        segments = chunk.get("segments") or []
        kept_this_chunk = 0
        if segments:
            for segment in segments:
                text = normalize_text(str(segment.get("text", "")))
                if not text:
                    continue
                start = float(segment.get("start", core_start))
                end = float(segment.get("end", start))
                # Segments ending inside the overlap zone belong to the previous chunk.
                if order > 0 and end <= core_start + 0.05:
                    removed_chars += len(text)
                    continue
                key = _segment_key(text)
                duplicate = any(
                    _segment_key(prev["text"]) == key
                    and start - 0.5 <= prev["end"]
                    and start >= prev["start"] - 1.0
                    for prev in merged_segments[-6:]
                )
                if duplicate:
                    removed_chars += len(text)
                    continue
                if trim and merged_segments:
                    original = text
                    text, removed = trim_overlap(merged_segments[-1]["text"], text)
                    removed_chars += removed
                    if not text:
                        if end > core_start + 0.5:
                            # The segment extends past the overlap zone: keep it rather
                            # than silently dropping new content.
                            text = original
                        else:
                            continue
                row: dict[str, Any] = {
                    "start": round(max(0.0, start), 3),
                    "end": round(max(start, end), 3),
                    "start_hms": hms(start),
                    "end_hms": hms(max(start, end)),
                    "text": text,
                    "chunk_id": chunk_id,
                }
                if segment.get("speaker"):
                    row["speaker"] = str(segment["speaker"])
                merged_segments.append(row)
                previous_global_end = max(previous_global_end, end)
                last_text = text
                kept_this_chunk += 1
        else:
            text = normalize_text(str(chunk.get("text", "")))
            if not text:
                warnings.append(f"{chunk_id} 没有文本内容")
                chunk_summaries.append({"chunk_id": chunk_id, "status": status, "segments": 0})
                continue
            if trim and last_text:
                original = text
                text, removed = trim_overlap(last_text, text)
                removed_chars += removed
                if not text:
                    if core_end - core_start > 0.5:
                        text = original
                    else:
                        chunk_summaries.append({"chunk_id": chunk_id, "status": status, "segments": 0})
                        continue
            if not text:
                chunk_summaries.append({"chunk_id": chunk_id, "status": status, "segments": 0})
                continue
            start = max(core_start, previous_global_end)
            row = {
                "start": round(start, 3),
                "end": round(max(start, core_end), 3),
                "start_hms": hms(start),
                "end_hms": hms(max(start, core_end)),
                "text": text,
                "chunk_id": chunk_id,
                "timing": "chunk-level",
            }
            merged_segments.append(row)
            previous_global_end = max(previous_global_end, core_end)
            last_text = text
            kept_this_chunk = 1
            warnings.append(f"{chunk_id} 没有词级时间戳，时间范围按整段估算。")

        chunk_summaries.append(
            {
                "chunk_id": chunk_id,
                "status": status,
                "core_time": f"{hms(core_start)}-{hms(core_end)}",
                "segments": kept_this_chunk,
            }
        )

    complete = bool(payload.get("complete", True)) and not failed
    text_parts = []
    for row in merged_segments:
        speaker = f"{row['speaker']}：" if row.get("speaker") else ""
        text_parts.append(f"[{row['start_hms']}] {speaker}{row['text']}")
    merged_text = "\n".join(text_parts)
    return {
        "source_file": payload.get("source_file"),
        "source_name": source_name,
        "duration_seconds": payload.get("duration_seconds"),
        "duration_hms": payload.get("duration_hms"),
        "backend": payload.get("backend"),
        "complete": complete,
        "segments": merged_segments,
        "text": merged_text,
        "failed_chunks": failed,
        "chunk_summaries": chunk_summaries,
        "stats": {
            "chunks": len(chunks),
            "kept_segments": len(merged_segments),
            "removed_overlap_chars": removed_chars,
        },
        "warnings": warnings,
    }


def write_markdown(merged: dict[str, Any], path: Path) -> None:
    lines = [
        f"# 合并转写：{merged['source_name']}",
        "",
        f"- 时长：{merged.get('duration_hms') or '未知'}",
        f"- 片段：{merged['stats']['chunks']} 段，保留 {merged['stats']['kept_segments']} 个时间片段",
        f"- 去重字符数：{merged['stats']['removed_overlap_chars']}",
        f"- 完整性：{'完整' if merged['complete'] else '**不完整（存在失败片段）**'}",
        "",
        "> 时间戳为原始录音的全局位置。说话人标签仅片段内有效。",
        "",
    ]
    for warning in merged.get("warnings") or []:
        lines.append(f"> 注意：{warning}")
    if merged.get("warnings"):
        lines.append("")
    for row in merged["segments"]:
        speaker = f"**{row['speaker']}**：" if row.get("speaker") else ""
        lines.append(f"- [{row['start_hms']}–{row['end_hms']}] {speaker}{row['text']}")
    if merged["failed_chunks"]:
        lines += ["", "## 失败片段", ""]
        for item in merged["failed_chunks"]:
            lines.append(f"- {item.get('chunk_id')} [{item.get('time_range', '?')}]：{item.get('error')}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transcripts", nargs="+", type=Path, help="transcript.json 文件（可多个）")
    parser.add_argument("--output", type=Path, default=None, help="合并 JSON 路径")
    parser.add_argument("--markdown", type=Path, default=None, help="合并 Markdown 路径")
    parser.add_argument("--no-trim", action="store_true", help="不按字符去重（仅删除片段级重复）")
    parser.add_argument("--json", action="store_true", help="把合并结果打印到 stdout")
    args = parser.parse_args(argv)

    sources = []
    errors = []
    for path in args.transcripts:
        if not path.is_file():
            errors.append(f"文件不存在：{path}")
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            errors.append(f"{path} 不是合法 JSON：{exc}")
            continue
        if "chunks" not in payload:
            errors.append(f"{path} 不是 transcribe_audio.py 生成的 transcript.json")
            continue
        merged = merge_source(payload, trim=not args.no_trim)
        merged["source_json"] = str(path)
        sources.append(merged)
    if errors:
        for error in errors:
            print(f"错误：{error}", file=sys.stderr)
        return 2
    if not sources:
        print("错误：没有可合并的转写文件。", file=sys.stderr)
        return 1

    output = args.output or (args.transcripts[0].parent / "merged.json")
    markdown = args.markdown or output.with_suffix(".md")
    payload = {
        "schema_version": 1,
        "sources": sources,
        "complete": all(source["complete"] for source in sources),
        "total_segments": sum(len(source["segments"]) for source in sources),
        "stats": {
            "sources": len(sources),
            "chunks": sum(source["stats"]["chunks"] for source in sources),
            "removed_overlap_chars": sum(source["stats"]["removed_overlap_chars"] for source in sources),
        },
        "warnings": sorted({w for source in sources for w in source.get("warnings") or []}),
    }
    write_json(output, payload)

    md_lines: list[str] = []
    for index, source in enumerate(sources, 1):
        if len(sources) > 1:
            md_lines.append(f"# 来源 {index}：{source['source_name']}")
            md_lines.append("")
        temp = output.with_name(f".merge-{index}.md")
        write_markdown(source, temp)
        md_lines.append(temp.read_text(encoding="utf-8"))
        temp.unlink(missing_ok=True)
    markdown.write_text("\n\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    print(f"合并完成：{len(sources)} 个来源 / {payload['total_segments']} 个时间片段 / 去重 {payload['stats']['removed_overlap_chars']} 字符")
    for source in sources:
        status = "完整" if source["complete"] else f"不完整（{len(source['failed_chunks'])} 段失败）"
        print(f"  - {source['source_name']}：{source['stats']['chunks']} 段，{status}")
    print(f"JSON：{output}")
    print(f"Markdown：{markdown}")
    if not payload["complete"]:
        print("警告：合并结果不完整；最终纪要必须标注缺失片段并提示人工复核。", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
