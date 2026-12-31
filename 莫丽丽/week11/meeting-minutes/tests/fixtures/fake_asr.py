#!/usr/bin/env python3
"""Deterministic fake ASR backend used by the offline test suite.

Contract (same as any ``command`` backend):
    python fake_asr.py <audio> <output.json> <chunk_id>

Writes JSON with chunk-local segment times. Set ``FAKE_ASR_FAIL`` to a chunk id
to simulate a backend failure for that chunk.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 4:
        print("usage: fake_asr.py <audio> <output.json> <chunk_id>", file=sys.stderr)
        return 2
    audio = Path(sys.argv[1])
    output = Path(sys.argv[2])
    chunk_id = sys.argv[3]
    if not audio.is_file():
        print(f"missing audio: {audio}", file=sys.stderr)
        return 2
    fail_for = os.environ.get("FAKE_ASR_FAIL", "")
    if fail_for and fail_for == chunk_id:
        print(f"simulated backend failure for {chunk_id}", file=sys.stderr)
        return 1
    payload = {
        "text": f"{chunk_id} 会议继续，项目进度正常。预算需要确认，下周给出方案。",
        "language": "zh",
        "segments": [
            {"start": 0.0, "end": 4.0, "text": f"{chunk_id} 会议继续，项目进度正常。"},
            {"start": 4.0, "end": 9.0, "text": "预算需要确认，下周给出方案。"},
        ],
        "warnings": [],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"transcribed {audio.name} -> {output.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
