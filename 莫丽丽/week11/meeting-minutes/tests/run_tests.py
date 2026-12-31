#!/usr/bin/env python3
"""Run the offline test suite with a stable, readable exit code.

Usage:
    python tests/run_tests.py [-v] [pattern]

Stdout-only output avoids PowerShell treating unittest's stderr progress dots as
a failed native command.
"""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("pattern", nargs="?", default="test_*.py")
    args = parser.parse_args()
    loader = unittest.TestLoader()
    suite = loader.discover(str(TESTS_DIR), pattern=args.pattern, top_level_dir=str(TESTS_DIR))
    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1, stream=sys.stdout)
    result = runner.run(suite)
    print(
        f"\n合计：{result.testsRun} 项，失败 {len(result.failures)}，错误 {len(result.errors)}，"
        f"跳过 {len(result.skipped)}"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
