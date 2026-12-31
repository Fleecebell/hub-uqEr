#!/usr/bin/env python3
"""Shared paths, configuration, and subprocess helpers for the meeting-minutes skill.

Everything is resolved relative to this file, so the skill keeps working when the
whole project directory is moved to another machine or drive. Machine-local tool
paths belong in ``config.local.json`` or environment variables, never in code.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SKILL_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SKILL_ROOT / "scripts"
REFERENCES_DIR = SKILL_ROOT / "references"
CONFIG_PATH = SKILL_ROOT / "config.local.json"
CONFIG_EXAMPLE_PATH = SKILL_ROOT / "config.example.json"


class DependencyError(RuntimeError):
    """Raised when an external tool or Python package is missing or unusable."""


def _detect_workspace() -> Path:
    """Locate the workspace that owns this skill.

    Priority: explicit environment variable, then the standard DSH layout
    ``<workspace>/.dsh/skills/meeting-minutes``, then the current directory.
    """
    override = os.environ.get("MEETING_MINUTES_WORKSPACE")
    if override:
        return Path(override).expanduser().resolve()
    if SKILL_ROOT.parent.name == "skills" and SKILL_ROOT.parent.parent.name == ".dsh":
        return SKILL_ROOT.parents[2]
    return Path.cwd().resolve()


WORKSPACE_ROOT = _detect_workspace()
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "output"
DEFAULT_WORK_DIR = WORKSPACE_ROOT / ".tmp" / "meeting-minutes"

_CONFIG_CACHE: dict[str, Any] | None = None


def configure_stdio() -> None:
    """Make Chinese output safe on Windows consoles and pipes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_config(path: Path | None = None, *, refresh: bool = False) -> dict[str, Any]:
    """Load ``config.local.json`` (optional). Missing file means empty config."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not refresh and path is None:
        return _CONFIG_CACHE
    target = path or CONFIG_PATH
    data: dict[str, Any] = {}
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise DependencyError(
                f"配置文件不是合法 JSON：{target}（第 {exc.lineno} 行：{exc.msg}）。"
                "请修正或删除该文件后重试。"
            ) from exc
        if not isinstance(data, dict):
            raise DependencyError(f"配置文件顶层必须是 JSON 对象：{target}")
    if path is None:
        _CONFIG_CACHE = data
    return data


def cfg_get(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Read ``a.b.c`` from the config mapping, returning default when absent."""
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _tool_candidates(name: str) -> list[Path]:
    """Conventional Windows/macOS/Linux install locations worth probing.

    Only generic vendor locations are listed; machine-specific directories must
    come from config or ``MEETING_MINUTES_TOOL_DIRS``.
    """
    candidates: list[Path] = []
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    program_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
    home = Path.home()

    if name in {"ffmpeg", "ffprobe"}:
        exe = f"{name}.exe"
        candidates += [
            Path(r"C:\ffmpeg\bin") / exe,
            program_files / "ffmpeg" / "bin" / exe,
            program_files_x86 / "ffmpeg" / "bin" / exe,
            local_appdata / "Microsoft" / "WinGet" / "Links" / exe,
            Path("/usr/bin") / name,
            Path("/usr/local/bin") / name,
            Path("/opt/homebrew/bin") / name,
        ]
    elif name == "soffice":
        candidates += [
            program_files / "LibreOffice" / "program" / "soffice.exe",
            program_files_x86 / "LibreOffice" / "program" / "soffice.exe",
            local_appdata / "Programs" / "LibreOffice" / "program" / "soffice.exe",
            Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
            Path("/usr/bin/soffice"),
            Path("/usr/local/bin/soffice"),
            home / "Applications" / "LibreOffice.app" / "Contents" / "MacOS" / "soffice",
        ]
    return candidates


def _extra_tool_dirs() -> list[Path]:
    raw = os.environ.get("MEETING_MINUTES_TOOL_DIRS", "")
    dirs: list[Path] = []
    for chunk in raw.replace(";", os.pathsep).split(os.pathsep):
        chunk = chunk.strip().strip('"')
        if chunk:
            dirs.append(Path(chunk).expanduser())
    return dirs


def resolve_tool(name: str, *, config: dict[str, Any] | None = None) -> str | None:
    """Resolve an external executable.

    Order: config ``tools.<name>``, env ``MEETING_MINUTES_<NAME>``, PATH,
    ``MEETING_MINUTES_TOOL_DIRS``, conventional install locations.
    """
    config = config if config is not None else load_config()
    configured = cfg_get(config, f"tools.{name}")
    env_key = f"MEETING_MINUTES_{name.upper()}"
    for value in (configured, os.environ.get(env_key)):
        if value:
            path = Path(str(value)).expanduser()
            if path.is_file():
                return str(path)
    found = shutil.which(name)
    if found:
        return found
    exe_name = f"{name}.exe" if os.name == "nt" else name
    search_dirs = _extra_tool_dirs()
    configured_ffmpeg = cfg_get(config, "tools.ffmpeg") or os.environ.get("MEETING_MINUTES_FFMPEG")
    if name in {"ffmpeg", "ffprobe"} and configured_ffmpeg:
        search_dirs.append(Path(str(configured_ffmpeg)).expanduser().parent)
    for directory in search_dirs:
        for candidate in (directory / exe_name, directory / name):
            if candidate.is_file():
                return str(candidate)
    for candidate in _tool_candidates(name):
        if candidate.is_file():
            return str(candidate)
    return None


def require_tool(name: str, *, purpose: str, config: dict[str, Any] | None = None) -> str:
    path = resolve_tool(name, config=config)
    if path:
        return path
    raise DependencyError(
        f"缺少外部程序 {name}（用于{purpose}）。请在 config.local.json 的 tools.{name} "
        f"填写可执行文件路径，或设置环境变量 MEETING_MINUTES_{name.upper()}，"
        f"或把所在目录加入 PATH / MEETING_MINUTES_TOOL_DIRS。"
    )


def run_command(
    cmd: Iterable[str | Path],
    *,
    timeout: float = 3600,
    check: bool = True,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with captured text output and no interactive prompts."""
    argv = [str(part) for part in cmd]
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(cwd) if cwd else None,
            env={**os.environ, **(env or {})},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
    except FileNotFoundError as exc:
        raise DependencyError(f"无法执行命令，文件不存在：{argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"命令超时（{timeout:g} 秒）：{' '.join(argv[:3])} ...") from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"命令执行失败（退出码 {proc.returncode}）：{' '.join(argv[:3])} ...\n"
            f"{detail[-2000:]}"
        )
    return proc


def human_bytes(value: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def hms(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_hms(value: str) -> float:
    """Accept ``HH:MM:SS``, ``MM:SS``, ``1h2m3s`` or plain seconds."""
    text = str(value).strip()
    if not text:
        raise ValueError("空的时间值")
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        raise ValueError(f"无法解析时间：{value}")
    match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", text, re.I)
    if match and any(match.groups()):
        hours, minutes, seconds = (float(g or 0) for g in match.groups())
        return hours * 3600 + minutes * 60 + seconds
    return float(text)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sanitize_filename(name: str, *, fallback: str = "会议纪要", max_length: int = 80) -> str:
    """Return a Windows-safe filename fragment (no extension, no path separators)."""
    value = unicodedata.normalize("NFKC", str(name or "")).strip()
    value = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", value)
    value = re.sub(r"\s+", "_", value)
    value = value.strip(" ._-")
    if not value:
        value = fallback
    return value[:max_length].rstrip(" ._-") or fallback


def scratch_dir(name: str = "meeting-minutes") -> Path:
    """Workspace-local scratch directory; never the C: drive temp folder."""
    base = os.environ.get("MEETING_MINUTES_SCRATCH")
    root = Path(base).expanduser() if base else WORKSPACE_ROOT / ".tmp"
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def print_error(message: str) -> None:
    print(f"错误：{message}", file=sys.stderr)


def print_warning(message: str) -> None:
    print(f"警告：{message}", file=sys.stderr)


def die(message: str, code: int = 1) -> int:
    print_error(message)
    return code


def ensure_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False
