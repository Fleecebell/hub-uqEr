#!/usr/bin/env python3
"""Parse timestamped transcript files (SRT/VTT) into evidence-friendly text.

The skill already accepts plain TXT/MD transcripts. This module adds the two
formats that transcription tools most often export, preserving cue numbers and
global timestamps so decisions/action items can cite them later.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import hms  # noqa: E402

TIMESTAMP_RE = re.compile(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?")
TIMESTAMP_LINE_RE = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?\s*$")
INDEX_LINE_RE = re.compile(r"^\s*\d{1,6}\s*$")
SPEAKER_LABEL_RE = re.compile(
    r"^\s*(?:说话人|發言人|发言人|speaker|spk|主持人|嘉宾|参会人|候选人|hr)\s*[#\-_ ]?\s*[\w一二三四五六七八九十]+?\s*$",
    re.I,
)
TAG_RE = re.compile(r"<[^>]+>")
VOICE_RE = re.compile(r"<v(?:\s+([^>]+))?>", re.I)


@dataclass
class Cue:
    index: int
    start: float | None
    end: float | None
    text: str
    speaker: str | None = None


@dataclass
class ParseResult:
    format: str
    cues: list[Cue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def timestamped(self) -> int:
        return sum(1 for cue in self.cues if cue.start is not None)

    @property
    def speaker_labeled(self) -> int:
        return sum(1 for cue in self.cues if cue.speaker)

    def time_range(self) -> tuple[float | None, float | None]:
        starts = [cue.start for cue in self.cues if cue.start is not None]
        ends = [cue.end for cue in self.cues if cue.end is not None]
        if not starts:
            return None, None
        return min(starts), max(ends) if ends else max(starts)


def parse_timestamp(value: str) -> float | None:
    match = TIMESTAMP_RE.search(value)
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int((match.group(4) or "0").ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def _clean_text(lines: list[str]) -> tuple[str, str | None]:
    speaker: str | None = None
    parts: list[str] = []
    for line in lines:
        voice = VOICE_RE.search(line)
        if voice and not speaker:
            speaker = voice.group(1).strip()
        line = TAG_RE.sub("", line)
        line = html.unescape(line).strip()
        if line:
            parts.append(line)
    return " ".join(parts).strip(), speaker


def _time_line(line: str) -> tuple[float | None, float | None]:
    if "-->" not in line:
        return None, None
    left, right = line.split("-->", 1)
    start = parse_timestamp(left)
    end = parse_timestamp(right)
    return start, end


def _blocks(text: str) -> list[list[str]]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    chunks = re.split(r"\n\s*\n", normalized)
    return [[line for line in chunk.split("\n") if line.strip()] for chunk in chunks if chunk.strip()]


def parse_srt(text: str) -> ParseResult:
    result = ParseResult(format="srt")
    if "WEBVTT" in text[:200].upper():
        result.warnings.append("文件扩展名为 .srt，但内容看起来是 WebVTT；已按 VTT 解析")
        return parse_vtt(text)
    for block in _blocks(text):
        time_line = next((line for line in block if "-->" in line), None)
        if time_line is None:
            # A block without a timecode: keep it as text, but flag it.
            content, _ = _clean_text(block)
            if content:
                result.cues.append(Cue(index=len(result.cues) + 1, start=None, end=None, text=content))
                result.warnings.append("发现一个没有时间码的字幕块，已按无时间文本保留")
            continue
        start, end = _time_line(time_line)
        if start is None or end is None:
            result.warnings.append(f"无法解析时间码：{time_line.strip()[:80]}")
            continue
        time_index = block.index(time_line)
        content, speaker = _clean_text(block[time_index + 1:])
        if not content:
            result.warnings.append(f"时间码 {time_line.strip()[:40]} 的片段没有文本，已跳过")
            continue
        if end < start:
            result.warnings.append(
                f"片段时间倒序（{hms(start)} → {hms(end)}），已按起点计时，请人工复核"
            )
            end = start
        result.cues.append(
            Cue(index=len(result.cues) + 1, start=start, end=end, text=content, speaker=speaker)
        )
    if not result.cues:
        result.warnings.append("SRT 中没有解析到任何字幕片段")
    return result


def parse_vtt(text: str) -> ParseResult:
    result = ParseResult(format="vtt")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    normalized = re.sub(r"^WEBVTT[^\n]*\n", "", normalized, count=1)
    for block in _blocks(normalized):
        first = block[0].strip().upper()
        if first.startswith(("NOTE", "STYLE", "REGION")):
            continue
        time_line = next((line for line in block if "-->" in line), None)
        if time_line is None:
            content, _ = _clean_text(block)
            if content:
                result.warnings.append("发现一个没有时间码的 VTT 块，已忽略其时间")
                result.cues.append(Cue(index=len(result.cues) + 1, start=None, end=None, text=content))
            continue
        start, end = _time_line(time_line)
        if start is None or end is None:
            result.warnings.append(f"无法解析 VTT 时间码：{time_line.strip()[:80]}")
            continue
        time_index = block.index(time_line)
        content, speaker = _clean_text(block[time_index + 1:])
        if not content:
            continue
        if end < start:
            result.warnings.append(f"VTT 片段时间倒序（{hms(start)} → {hms(end)}），已按起点计时")
            end = start
        result.cues.append(
            Cue(index=len(result.cues) + 1, start=start, end=end, text=content, speaker=speaker)
        )
    if not result.cues:
        result.warnings.append("VTT 中没有解析到任何字幕片段")
    return result


def format_cue(cue: Cue) -> str:
    if cue.start is None:
        prefix = "[无时间码]"
    elif cue.end is None or abs(cue.end - cue.start) < 0.001:
        prefix = f"[{hms(cue.start)}]"
    else:
        prefix = f"[{hms(cue.start)}–{hms(cue.end)}]"
    speaker = f"{cue.speaker}：" if cue.speaker else ""
    return f"{prefix} {speaker}{cue.text}"


def _looks_like_speaker(line: str) -> bool:
    value = line.strip()
    if not value or len(value) > 30:
        return False
    if TIMESTAMP_LINE_RE.match(value) or INDEX_LINE_RE.match(value):
        return False
    if any(mark in value for mark in "。！？，；：,.!?;:"):
        return False
    return bool(SPEAKER_LABEL_RE.match(value) or len(value) <= 20)


def parse_plain_transcript(text: str) -> ParseResult | None:
    """Parse plain-text transcripts shaped as ``index / speaker / time / text``.

    This is a common export from transcription tools that write no blank lines
    between cues. Returns ``None`` when the pattern is not clearly present, so
    ordinary notes keep the normal Markdown/TXT behavior.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").split("\n")
    stripped = [line.strip() for line in lines]
    candidates: list[dict[str, Any]] = []
    for index, line in enumerate(stripped):
        if not TIMESTAMP_LINE_RE.match(line):
            continue
        start_seconds = parse_timestamp(line)
        if start_seconds is None:
            continue
        speaker: str | None = None
        cue_index: int | None = None
        cell_start = index
        if index >= 2 and INDEX_LINE_RE.match(stripped[index - 2]) and _looks_like_speaker(stripped[index - 1]):
            cue_index = int(stripped[index - 2])
            speaker = stripped[index - 1]
            cell_start = index - 2
        elif index >= 1 and SPEAKER_LABEL_RE.match(stripped[index - 1]):
            speaker = stripped[index - 1]
            cell_start = index - 1
        elif index == 0 or not stripped[index - 1]:
            cell_start = index
        else:
            # A time line immediately after ordinary prose: may be a note, not a cue.
            continue
        candidates.append(
            {
                "cell_start": cell_start,
                "time_index": index,
                "start": start_seconds,
                "speaker": speaker,
                "cue_index": cue_index,
            }
        )
    if len(candidates) < 2:
        return None
    result = ParseResult(format="txt")
    for position, candidate in enumerate(candidates):
        text_end = candidates[position + 1]["cell_start"] if position + 1 < len(candidates) else len(stripped)
        content_lines = [
            line
            for line in stripped[candidate["time_index"] + 1:text_end]
            if line
        ]
        content, voice_speaker = _clean_text(content_lines)
        if not content:
            result.warnings.append(f"时间码 {hms(candidate['start'])} 的片段没有文本，已跳过")
            continue
        end = candidates[position + 1]["start"] if position + 1 < len(candidates) else None
        if end is not None and end < candidate["start"]:
            end = candidate["start"]
        result.cues.append(
            Cue(
                index=len(result.cues) + 1,
                start=candidate["start"],
                end=end,
                text=content,
                speaker=voice_speaker or candidate["speaker"],
            )
        )
    if not result.cues:
        return None
    result.warnings.append(
        "检测到纯文本时间戳转写格式（序号/说话人/开始时间/文本）；"
        "结束时间按下一段开始时间估算，最后一段只有开始时间。"
    )
    if any(cue.speaker and re.match(r"^(说话人|speaker|spk)", cue.speaker, re.I) for cue in result.cues):
        result.warnings.append("说话人标签由转写工具生成（如“说话人1”），不是真实姓名；请勿直接当作参会人姓名。")
    return result


def summarize(result: ParseResult) -> dict[str, Any]:
    start, end = result.time_range()
    return {
        "format": result.format,
        "cue_count": len(result.cues),
        "timestamped_cues": result.timestamped,
        "speaker_labeled_cues": result.speaker_labeled,
        "start_seconds": round(start, 3) if start is not None else None,
        "end_seconds": round(end, 3) if end is not None else None,
        "start_hms": hms(start) if start is not None else None,
        "end_hms": hms(end) if end is not None else None,
    }
