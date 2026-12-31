"""Shared helpers for the offline test suite (no network, no external API)."""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import unittest
import wave
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = SKILL_ROOT / "scripts"
EXAMPLES = SKILL_ROOT / "examples"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

sys.path.insert(0, str(SCRIPTS))

from _common import WORKSPACE_ROOT, resolve_tool  # noqa: E402

TEST_ROOT = WORKSPACE_ROOT / ".tmp" / "meeting-minutes" / "tests"


def run_script(script: str, *args: str, env_extra: dict[str, str] | None = None, timeout: int = 300):
    env = {**os.environ}
    env.pop("MEETING_MINUTES_ASR_BACKEND", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *[str(arg) for arg in args]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(SKILL_ROOT),
        env=env,
        timeout=timeout,
    )


def make_temp_dir(name: str) -> Path:
    """Create a unique directory with inherited (writable) ACLs.

    ``tempfile.mkdtemp`` creates a 0700 directory on Windows, which the DSH file
    sandbox refuses to write into; a normal mkdir inherits the workspace's ACL.
    """
    import uuid

    TEST_ROOT.mkdir(parents=True, exist_ok=True)
    path = TEST_ROOT / f"{name}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def write_wav(path: Path, seconds: float = 75, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        frames = bytearray()
        for index in range(int(sample_rate * seconds)):
            value = int(900 * math.sin(2 * math.pi * 220 * index / sample_rate))
            frames += struct.pack("<h", value)
        handle.writeframes(bytes(frames))
    return path


def fake_command_template() -> str:
    fake = FIXTURES / "fake_asr.py"
    return f'"{sys.executable}" "{fake}" {{audio}} {{output}} {{chunk_id}}'


def make_docx(path: Path) -> Path:
    from docx import Document

    document = Document()
    document.add_heading("项目周会材料", level=1)
    document.add_heading("议程", level=2)
    document.add_paragraph("本次会议讨论预算与排期。")
    document.add_paragraph("预算复核", style="List Bullet")
    document.add_paragraph("排期确认", style="List Bullet")
    table = document.add_table(rows=3, cols=2)
    table.style = "Table Grid"
    data = [("项目", "金额"), ("存储扩容", "120 万"), ("测试资源", "2 人月")]
    for row_index, row in enumerate(data):
        for column_index, value in enumerate(row):
            table.cell(row_index, column_index).text = value
    document.core_properties.title = "项目周会材料"
    document.core_properties.author = "测试"
    document.save(str(path))
    return path


def valid_minutes_text() -> str:
    return (EXAMPLES / "sample-minutes.md").read_text(encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class SkillTestCase(unittest.TestCase):
    """Base class that gives each test an isolated workspace-local temp dir."""

    def setUp(self) -> None:
        self.tmp = make_temp_dir(self.__class__.__name__)

    def tearDown(self) -> None:
        cleanup(self.tmp)


def ffmpeg_available() -> bool:
    return bool(resolve_tool("ffmpeg") and resolve_tool("ffprobe"))


def require_audio_tools() -> None:
    if not ffmpeg_available():
        raise unittest.SkipTest(
            "FFmpeg/ffprobe not found; set MEETING_MINUTES_FFMPEG / MEETING_MINUTES_FFPROBE "
            "or use config.local.json to enable audio integration tests."
        )
