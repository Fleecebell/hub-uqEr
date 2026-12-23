"""DeepSearch 联网搜索 Agent 的 Flask Web 应用。

运行：
    python app.py
然后打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generator

from flask import Flask, Response, jsonify, request, send_from_directory

from agent import AgentError, DISPLAY_MODEL_NAME, WebSearchAgent

ROOT = Path(__file__).resolve().parent
SHANGHAI_TZ = timezone(timedelta(hours=8))


def load_dotenv(path: Path) -> None:
    """不依赖 python-dotenv 的轻量 .env 加载器。已存在的环境变量优先。"""

    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_dotenv(ROOT / ".env")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("deepsearch")

API_KEY = (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY") or "").strip()
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
MODEL_ID = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash").strip()
DISPLAY_MODEL = os.environ.get("DEEPSEEK_MODEL_NAME", DISPLAY_MODEL_NAME).strip()
HOST = os.environ.get("HOST", "127.0.0.1").strip()
PORT = int(os.environ.get("PORT", "8000"))

agent: WebSearchAgent | None = None
if API_KEY:
    agent = WebSearchAgent(
        api_key=API_KEY,
        base_url=BASE_URL,
        model=MODEL_ID,
        display_model=DISPLAY_MODEL,
    )
else:
    logger.warning("未检测到 DEEPSEEK_API_KEY，网页可以打开，但无法发起对话。")

app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
try:
    app.json.ensure_ascii = False
except Exception:
    pass


@app.after_request
def add_security_headers(response: Response) -> Response:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.get("/")
def index() -> Response:
    response = send_from_directory(ROOT / "static", "index.html")
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/favicon.ico")
def favicon() -> Response:
    return send_from_directory(ROOT / "static", "favicon.svg", mimetype="image/svg+xml")


@app.get("/api/health")
def health() -> Response:
    now = datetime.now(SHANGHAI_TZ)
    return jsonify(
        {
            "ok": agent is not None,
            "key_configured": bool(API_KEY),
            "model": DISPLAY_MODEL,
            "model_id": MODEL_ID,
            "base_url": BASE_URL,
            "search_engines": ["Bing RSS", "360 搜索"],
            "today": now.strftime("%Y年%m月%d日"),
            "date_iso": now.strftime("%Y-%m-%d"),
            "server_time": now.isoformat(timespec="seconds"),
        }
    )


def _sse(event: dict[str, Any]) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n\n"


@app.post("/api/chat")
def chat() -> Response:
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    history = payload.get("history") or []
    if not isinstance(history, list):
        history = []
    if not message:
        return jsonify({"error": "请输入问题后再发送。"}), 400
    if len(message) > 6000:
        return jsonify({"error": "问题过长，请压缩到 6000 字以内。"}), 413
    if agent is None:
        return jsonify({"error": "服务端未配置 DEEPSEEK_API_KEY，请检查 .env 文件。"}), 503

    def generate() -> Generator[str, None, None]:
        started = time.time()
        try:
            for event in agent.stream(message, history):
                yield _sse(event)
        except AgentError as exc:
            logger.warning("Agent error: %s", exc)
            yield _sse({"type": "error", "message": str(exc)})
        except GeneratorExit:
            raise
        except Exception:
            logger.exception("Unexpected error while streaming")
            yield _sse(
                {
                    "type": "error",
                    "message": "服务器处理请求时出错。请查看服务端日志，或稍后重试。",
                }
            )
        finally:
            logger.info("chat finished in %.2fs", time.time() - started)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


def main() -> None:
    logger.info("DeepSearch starting on http://%s:%s", HOST, PORT)
    logger.info("Model: %s (%s)", DISPLAY_MODEL, MODEL_ID)
    logger.info("Search backends: Bing RSS + 360")
    app.run(host=HOST, port=PORT, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
