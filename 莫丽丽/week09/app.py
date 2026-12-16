"""PyCharm: run this file to start the local web app."""
import asyncio
import importlib.util
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from award_agent.chat import answer
from award_agent.library import Library
from award_agent.llm import ModelError

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "web"
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}


def settings():
    return {"count": len(Library().store.notices),
            "model": bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")),
            "mcp": importlib.util.find_spec("mcp") is not None,
            "remote": bool(os.getenv("AWARD_MCP_URL"))}


def chat(payload):
    question = payload.get("question", "")
    if not isinstance(question, str) or not 0 < len(question.strip()) <= 2000:
        raise ValueError("问题长度应为 1 到 2000 字。")
    history = payload.get("history", [])
    if not isinstance(history, list) or len(history) > 12 or len(history) % 2:
        raise ValueError("历史对话格式错误。")
    clean = []
    for index, item in enumerate(history):
        role = "assistant" if index % 2 else "user"
        if not isinstance(item, dict) or item.get("role") != role or not isinstance(item.get("content"), str):
            raise ValueError("对话角色或内容错误。")
        clean.append({"role": role, "content": item["content"][:3000]})
    mode = payload.get("mode", "function_call")
    engine = payload.get("engine", "rules")
    if mode not in {"mcp", "remote", "function_call"}:
        raise ValueError("请选择工具连接方式。")
    if engine == "model" and not settings()["model"]:
        raise ValueError("请在 app.py 运行配置中填写 LLM_API_KEY，并重启服务。")
    return asyncio.run(answer(question.strip(), engine, mode, clean))


def explain(exc):
    while getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]
    if isinstance(exc, (ModelError, ValueError)):
        return str(exc)
    if isinstance(exc, ImportError):
        return "请在当前解释器安装 requirements.txt 中的 MCP 依赖。"
    return "请求失败，请检查工具服务、模型接口和网络。"


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and self.headers.get(
            "Origin", f"http://{host}") == f"http://{host}"

    def send_body(self, status, body, kind="application/json"):
        if kind == "application/json":
            body = json.dumps(body, ensure_ascii=False).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/api/settings":
            return self.send_body(200, settings())
        if path in ASSETS:
            name, kind = ASSETS[path]
            return self.send_body(200, (STATIC / name).read_bytes(), kind)
        self.send_error(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        if self.path != "/api/chat":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 160000:
                raise ValueError("请求长度超出范围。")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求格式错误。")
            result = chat(data)
        except Exception as exc:
            return self.send_body(400, {"error": explain(exc)})
        self.send_body(200, result)


if __name__ == "__main__":
    port = int(os.getenv("AWARD_PORT", "8765"))
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"打开网页 http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
