"""Long-recording segmentation test (opt-in, downloads nothing).

Enable with MEETING_MINUTES_LONG_TEST=1. It generates a real 3-hour silent MP3
and runs the plan-only path, proving that a 2-3 hour recording is split into
bounded, overlapping chunks without calling any speech backend.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

from helpers import SkillTestCase, read_json, require_audio_tools, resolve_tool, run_script

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from transcribe_audio import auto_chunk_seconds  # noqa: E402


class DummyRemoteBackend:
    max_chunk_bytes = 24 * 1024 * 1024


class AutoChunkPlannerTests(unittest.TestCase):
    def test_three_hour_recording_respects_upload_limit(self) -> None:
        duration = 3 * 3600
        normalized_bytes = int(duration * 64_000 / 8)  # 64 kbps MP3
        seconds = auto_chunk_seconds(
            duration, normalized_bytes, DummyRemoteBackend(), {}, max_chunk_seconds=1800
        )
        self.assertGreaterEqual(seconds, 60)
        self.assertLessEqual(seconds, 1800)
        estimated_bytes = seconds * (normalized_bytes / duration)
        self.assertLessEqual(estimated_bytes, DummyRemoteBackend.max_chunk_bytes * 0.9)

    def test_local_backend_uses_configured_default(self) -> None:
        class Local:
            max_chunk_bytes = None

        seconds = auto_chunk_seconds(3600, 1, Local(), {"asr": {"chunk_seconds": 900}}, 1800)
        self.assertEqual(seconds, 900)


@unittest.skipUnless(
    os.environ.get("MEETING_MINUTES_LONG_TEST") == "1",
    "set MEETING_MINUTES_LONG_TEST=1 to run the 3-hour segmentation test",
)
class LongRecordingPlanTests(SkillTestCase):
    def test_three_hour_audio_plan(self) -> None:
        require_audio_tools()
        ffmpeg = resolve_tool("ffmpeg")
        source = self.tmp / "three-hours.mp3"
        import subprocess

        subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                "-t", "10800", "-b:a", "32k", str(source),
            ],
            check=True,
            timeout=600,
        )
        output = self.tmp / "plan"
        result = run_script(
            "transcribe_audio.py", str(source),
            "--output-dir", str(output),
            "--backend", "command",
            "--chunk-seconds", "900",
            "--overlap-seconds", "5",
            "--plan-only",
            timeout=1200,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = read_json(output / "plan.json")
        self.assertEqual(plan["chunk_count"], 12)
        self.assertEqual(plan["chunks"][0]["chunk_start_seconds"], 0)
        self.assertEqual(plan["chunks"][1]["chunk_start_seconds"], 895)
        self.assertAlmostEqual(plan["chunks"][-1]["core_end_seconds"], 10800, delta=1.0)
        for chunk in plan["chunks"]:
            span = chunk["chunk_end_seconds"] - chunk["chunk_start_seconds"]
            # Interior chunks include overlap on both sides: 900 + 2 * 5 seconds.
            self.assertLessEqual(span, 910.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
