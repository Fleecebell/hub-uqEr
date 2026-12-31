#!/usr/bin/env python3
"""Pluggable speech-to-text backends for the meeting-minutes skill.

Supported backends
------------------
``faster-whisper``
    Local, offline after the model has been downloaded. No upload limit.
``openai``
    Remote OpenAI-compatible transcription API (Whisper / gpt-4o-transcribe).
    Requires an API key in an environment variable; never in a config file.
``command``
    Any user-supplied command (local engine, internal gateway, other vendor).
    The command receives one audio chunk and returns text or JSON. This is the
    escape hatch for remote services that do not use the OpenAI protocol.

Nothing here assumes that a chat model or an OpenAI-compatible *chat* endpoint
can transcribe audio. Without a configured/available backend, callers must
report the dependency gap instead of pretending success.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import DependencyError, cfg_get, load_config  # noqa: E402


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "start": round(max(0.0, float(self.start)), 3),
            "end": round(max(0.0, float(self.end)), 3),
            "text": self.text.strip(),
        }
        if self.speaker:
            payload["speaker"] = self.speaker
        return payload


@dataclass
class BackendResult:
    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    warnings: list[str] = field(default_factory=list)
    raw: dict[str, Any] | None = None


class BaseBackend:
    name = "base"
    supports_timestamps = True
    supports_diarization = False
    max_chunk_bytes: int | None = None
    docs = ""

    def availability(self) -> tuple[bool, str]:
        raise NotImplementedError

    def transcribe(self, audio_path: Path, *, language: str | None, diarize: bool) -> BackendResult:
        raise NotImplementedError


class FasterWhisperBackend(BaseBackend):
    name = "faster-whisper"
    supports_diarization = False
    docs = "本地开源语音识别，首次使用需下载模型（需要网络与磁盘空间）。"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config if config is not None else load_config()
        self.model_name = str(cfg_get(config, "asr.faster_whisper.model", "large-v3"))
        self.device = str(cfg_get(config, "asr.faster_whisper.device", "auto"))
        self.compute_type = str(cfg_get(config, "asr.faster_whisper.compute_type", "auto"))
        self.beam_size = int(cfg_get(config, "asr.faster_whisper.beam_size", 5))
        self.vad_filter = bool(cfg_get(config, "asr.faster_whisper.vad_filter", True))
        self._models: dict[str, Any] = {}
        self._config = config

    def availability(self) -> tuple[bool, str]:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False, (
                "未安装 faster-whisper。安装：python -m pip install faster-whisper"
                "（或改用 command / openai 后端）。"
            )
        try:
            from faster_whisper import WhisperModel  # noqa: F401
        except Exception as exc:  # pragma: no cover
            return False, f"faster-whisper 已安装但无法导入：{exc}"
        return True, f"faster-whisper 可用，模型 {self.model_name}（首次运行会下载模型）"

    def _load_model(self) -> Any:
        if self.model_name in self._models:
            return self._models[self.model_name]
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise DependencyError(
                "缺少 faster-whisper，无法进行本地语音识别。"
                "请运行 python -m pip install faster-whisper，或配置其他后端。"
            ) from exc
        try:
            model = WhisperModel(
                self.model_name,
                device=self.device if self.device != "auto" else "auto",
                compute_type=self.compute_type if self.compute_type != "auto" else "auto",
            )
        except Exception as exc:
            raise RuntimeError(
                f"加载 faster-whisper 模型 {self.model_name} 失败：{exc}。"
                "首次使用需要联网下载模型；离线环境请把模型放到本地并设置 "
                "asr.faster_whisper.model 为本地模型目录。"
            ) from exc
        self._models[self.model_name] = model
        return model

    def transcribe(self, audio_path: Path, *, language: str | None, diarize: bool) -> BackendResult:
        model = self._load_model()
        warnings: list[str] = []
        if diarize:
            warnings.append("faster-whisper 后端不支持说话人区分，已忽略 --diarize。")
        try:
            segments_iter, info = model.transcribe(
                str(audio_path),
                language=language or None,
                beam_size=self.beam_size,
                vad_filter=self.vad_filter,
                word_timestamps=False,
            )
            segments: list[Segment] = []
            for item in segments_iter:
                text = str(getattr(item, "text", "")).strip()
                if not text:
                    continue
                segments.append(
                    Segment(start=float(item.start), end=float(item.end), text=text)
                )
        except Exception as exc:
            raise RuntimeError(f"faster-whisper 转写失败：{exc}") from exc
        detected = getattr(info, "language", None)
        if language and detected and str(detected).lower() != language.lower():
            warnings.append(
                f"指定语言 {language}，但识别器判定为 {detected}；请复核转写文本。"
            )
        return BackendResult(
            text=" ".join(seg.text for seg in segments).strip(),
            segments=segments,
            language=str(detected) if detected else language,
            warnings=warnings,
        )


class OpenAIWhisperBackend(BaseBackend):
    name = "openai"
    supports_diarization = True
    docs = "远程 OpenAI 兼容语音转写接口；会把音频片段上传到配置的服务商。"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config if config is not None else load_config()
        self.model = str(cfg_get(config, "asr.openai.model", "whisper-1"))
        self.diarize_model = str(cfg_get(config, "asr.openai.diarize_model", "gpt-4o-transcribe-diarize"))
        self.api_key_env = str(cfg_get(config, "asr.openai.api_key_env", "OPENAI_API_KEY"))
        self.base_url = cfg_get(config, "asr.openai.base_url") or os.environ.get("OPENAI_BASE_URL")
        max_mb = float(cfg_get(config, "asr.openai.max_upload_mb", 24))
        self.max_chunk_bytes = int(max_mb * 1024 * 1024)
        self.timeout = float(cfg_get(config, "asr.openai.timeout_seconds", 900))
        self._config = config

    def _api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None

    def availability(self) -> tuple[bool, str]:
        try:
            import openai  # noqa: F401
        except ImportError:
            return False, (
                "未安装 openai SDK。安装：python -m pip install openai，"
                "并确保把 API key 放在环境变量中（默认 OPENAI_API_KEY）。"
            )
        if not self._api_key():
            return False, (
                f"未设置环境变量 {self.api_key_env}，openai 后端不可用。"
                "请在当前 shell 中设置密钥后重试；不要把密钥写进配置文件或日志。"
            )
        endpoint = self.base_url or "OpenAI 官方地址"
        return True, f"openai 后端可用（模型 {self.model}，接口 {endpoint}）"

    def transcribe(self, audio_path: Path, *, language: str | None, diarize: bool) -> BackendResult:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise DependencyError(
                "缺少 openai SDK，无法使用远程转写。请运行 python -m pip install openai。"
            ) from exc
        key = self._api_key()
        if not key:
            raise DependencyError(
                f"未设置环境变量 {self.api_key_env}；拒绝在无凭据时调用远程接口。"
            )
        client = OpenAI(api_key=key, base_url=self.base_url or None, timeout=self.timeout)
        warnings: list[str] = []
        model = self.diarize_model if diarize else self.model

        def call(**kwargs: Any) -> Any:
            with audio_path.open("rb") as handle:
                return client.audio.transcriptions.create(model=model, file=handle, **kwargs)

        if diarize:
            response = call(response_format="diarized_json", chunking_strategy="auto")
            raw_segments = getattr(response, "segments", None) or []
            if not raw_segments:
                raise RuntimeError("远程接口返回了 diarized_json，但没有 segments；无法确定时间戳。")
            segments = []
            for item in raw_segments:
                row = item.model_dump() if hasattr(item, "model_dump") else dict(item)
                segments.append(
                    Segment(
                        start=float(row.get("start") or 0),
                        end=float(row.get("end") or 0),
                        text=str(row.get("text") or ""),
                        speaker=str(row["speaker"]) if row.get("speaker") else None,
                    )
                )
            warnings.append("说话人标签由服务商生成，可能跨片段重置，不能直接当作真实姓名。")
            text = " ".join(seg.text for seg in segments if seg.text).strip()
            return BackendResult(text=text, segments=segments, language=language, warnings=warnings)

        kwargs: dict[str, Any] = {}
        if language:
            kwargs["language"] = language
        try:
            response = call(response_format="verbose_json", **kwargs)
        except Exception as exc:
            message = str(exc)
            if "verbose_json" not in message and "response_format" not in message:
                raise RuntimeError(f"远程转写失败：{message}") from exc
            warnings.append("该模型不支持 verbose_json，已退回纯文本响应；本段没有词级时间戳。")
            response = call(**kwargs)
        segments = []
        for item in (getattr(response, "segments", None) or []):
            row = item.model_dump() if hasattr(item, "model_dump") else dict(item)
            text = str(row.get("text") or "").strip()
            if text:
                segments.append(
                    Segment(
                        start=float(row.get("start") or 0),
                        end=float(row.get("end") or 0),
                        text=text,
                    )
                )
        text = str(getattr(response, "text", "") or "").strip()
        return BackendResult(
            text=text,
            segments=segments,
            language=str(getattr(response, "language", "") or language or "") or None,
            warnings=warnings,
        )


class CommandBackend(BaseBackend):
    name = "command"
    supports_timestamps = True
    docs = (
        "用户自定义命令后端：命令接收一个音频片段，返回文本或 JSON。"
        "模板占位符：{audio} {output} {start} {end} {chunk_id} {language}。"
    )

    def __init__(self, config: dict[str, Any] | None = None, template: str | list[str] | None = None) -> None:
        config = config if config is not None else load_config()
        raw = template if template is not None else cfg_get(config, "asr.command.argv")
        if raw is None:
            raw = cfg_get(config, "asr.command.template")
        self.raw_template = raw
        self.timeout = float(cfg_get(config, "asr.command.timeout_seconds", 3600))
        self._config = config

    def _argv(self) -> list[str] | None:
        if not self.raw_template:
            return None
        if isinstance(self.raw_template, list):
            return [str(part) for part in self.raw_template]
        text = str(self.raw_template)
        try:
            parts = shlex.split(text, posix=False)
        except ValueError:
            parts = text.split()
        cleaned: list[str] = []
        for part in parts:
            if len(part) >= 2 and part[0] == part[-1] and part[0] in {'"', "'"}:
                part = part[1:-1]
            cleaned.append(part)
        return cleaned

    def availability(self) -> tuple[bool, str]:
        argv = self._argv()
        if not argv:
            return False, (
                "未配置 command 后端。请在 config.local.json 的 asr.command.argv 或 "
                "asr.command.template 中填写命令模板，或传入 --command-template。"
            )
        executable = argv[0]
        if not (shutil.which(executable) or Path(executable).is_file()):
            return False, f"command 后端的可执行文件不存在：{executable}。请检查配置。"
        if not any("{audio}" in part for part in argv):
            return False, "command 模板缺少 {audio} 占位符，无法传入音频文件。"
        return True, "command 后端已配置。"

    def transcribe(self, audio_path: Path, *, language: str | None, diarize: bool) -> BackendResult:
        argv = self._argv()
        if not argv:
            raise DependencyError("command 后端未配置命令模板，无法转写。")
        if diarize:
            raise DependencyError("command 后端不支持 --diarize；请让命令自行处理说话人，或关闭该选项。")
        output_path = audio_path.with_name(audio_path.stem + ".asr.json")
        output_path.unlink(missing_ok=True)
        values = {
            "audio": str(audio_path),
            "output": str(output_path),
            "start": "0",
            "end": "0",
            "chunk_id": audio_path.stem,
            "language": language or "",
        }
        try:
            rendered = [part.format(**values) for part in argv]
        except (KeyError, IndexError, ValueError) as exc:
            raise DependencyError(
                f"command 模板占位符有误（{exc}）。可用占位符："
                "{audio} {output} {start} {end} {chunk_id} {language}。"
            ) from exc
        try:
            proc = subprocess.run(
                rendered,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
        except FileNotFoundError as exc:
            raise DependencyError(f"无法执行 command 后端命令：{rendered[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"command 后端超时（{self.timeout:g} 秒）。") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-1500:]
            raise RuntimeError(f"command 后端退出码 {proc.returncode}：{detail}")

        warnings: list[str] = []
        if proc.stderr.strip():
            warnings.append("command 后端 stderr：" + proc.stderr.strip()[-800:])
        payload: Any = None
        if "{output}" in str(self.raw_template) and output_path.exists():
            raw = output_path.read_text(encoding="utf-8-sig").strip()
            output_path.unlink(missing_ok=True)
        else:
            raw = proc.stdout.strip()
        if not raw:
            return BackendResult(text="", warnings=warnings + ["command 后端未返回任何文本。"])
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return BackendResult(text=raw, warnings=warnings)
        if isinstance(payload, str):
            return BackendResult(text=payload, warnings=warnings)
        if not isinstance(payload, dict):
            raise RuntimeError("command 后端返回的 JSON 既不是对象也不是字符串。")
        segments = []
        for row in payload.get("segments") or []:
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            segments.append(
                Segment(
                    start=float(row.get("start") or 0),
                    end=float(row.get("end") or 0),
                    text=text,
                    speaker=str(row["speaker"]) if row.get("speaker") else None,
                )
            )
        text = str(payload.get("text") or " ".join(seg.text for seg in segments)).strip()
        warnings.extend(str(w) for w in payload.get("warnings") or [])
        return BackendResult(
            text=text,
            segments=segments,
            language=str(payload.get("language") or language or "") or None,
            warnings=warnings,
            raw=payload,
        )


BACKENDS: dict[str, type[BaseBackend]] = {
    "faster-whisper": FasterWhisperBackend,
    "openai": OpenAIWhisperBackend,
    "command": CommandBackend,
}


def build_backend(
    name: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    command_template: str | list[str] | None = None,
) -> BaseBackend:
    config = config if config is not None else load_config()
    chosen = name or os.environ.get("MEETING_MINUTES_ASR_BACKEND") or cfg_get(config, "asr.backend") or "faster-whisper"
    chosen = str(chosen).strip()
    if chosen not in BACKENDS:
        raise DependencyError(
            f"未知的语音识别后端 {chosen!r}。可选：{', '.join(sorted(BACKENDS))}。"
            "请检查 config.local.json 的 asr.backend。"
        )
    if chosen == "command":
        return CommandBackend(config, template=command_template)
    return BACKENDS[chosen](config)


def describe_asr(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return backend readiness information without doing any network call."""
    config = config if config is not None else load_config()
    chosen = os.environ.get("MEETING_MINUTES_ASR_BACKEND") or cfg_get(config, "asr.backend") or "faster-whisper"
    try:
        backend = build_backend(str(chosen), config=config)
        available, message = backend.availability()
        return {
            "backend": backend.name,
            "available": available,
            "message": message,
            "supports_diarization": backend.supports_diarization,
            "max_chunk_bytes": backend.max_chunk_bytes,
        }
    except Exception as exc:
        return {"backend": str(chosen), "available": False, "message": str(exc)}
