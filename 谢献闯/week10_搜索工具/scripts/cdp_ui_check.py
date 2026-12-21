"""可选的浏览器交互冒烟测试（Chrome DevTools Protocol）。

需要先启动 Flask，并以远程调试端口启动 Chrome/Edge，例如：
    chrome.exe --headless=new --remote-debugging-port=9223 --remote-allow-origins=* http://127.0.0.1:8000

然后：
    python scripts/cdp_ui_check.py --port 9223 --question "今天北京天气怎么样？"

脚本会真实地在网页输入问题、点击发送、等待流式回答结束，并输出界面中的
回答、检索轨迹、来源卡片和截图。它不依赖 Selenium/Playwright。
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import requests
import websocket


def get_page(port: int) -> dict:
    for _ in range(30):
        try:
            targets = requests.get(f"http://127.0.0.1:{port}/json", timeout=2).json()
            for target in targets:
                if target.get("type") == "page" and target.get("url", "").startswith("http"):
                    return target
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("没有找到可用的页面 target")


class CDP:
    def __init__(self, ws_url: str) -> None:
        self.ws = websocket.create_connection(ws_url, timeout=10, suppress_origin=True)
        self.next_id = 0
        self.events: list[dict] = []
        self.page_errors: list[str] = []

    def send(self, method: str, params: dict | None = None):
        self.next_id += 1
        current_id = self.next_id
        self.ws.send(json.dumps({"id": current_id, "method": method, "params": params or {}}))
        while True:
            raw = self.ws.recv()
            if not raw:
                continue
            message = json.loads(raw)
            if message.get("id") == current_id:
                if "error" in message:
                    raise RuntimeError(f"{method} failed: {message['error']}")
                return message.get("result", {})
            self._record(message)

    def _record(self, message: dict) -> None:
        self.events.append(message)
        method = message.get("method")
        if method == "Runtime.exceptionThrown":
            details = message.get("params", {}).get("exceptionDetails", {})
            text = details.get("text", "")
            exception = details.get("exception", {}).get("description", "")
            self.page_errors.append(f"{text}: {exception}".strip(": "))
        elif method == "Runtime.consoleAPICalled":
            params = message.get("params", {})
            if params.get("type") in {"error", "warning"}:
                args = []
                for item in params.get("args", []):
                    args.append(item.get("value") or item.get("description") or "")
                self.page_errors.append("console: " + " ".join(str(item) for item in args)[:400])

    def evaluate(self, expression: str, await_promise: bool = False):
        result = self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
                "userGesture": True,
            },
        )
        return result.get("result", {}).get("value")

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9223)
    parser.add_argument("--question", default="今天北京天气怎么样？")
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()

    target = get_page(args.port)
    cdp = CDP(target["webSocketDebuggerUrl"])
    cdp.send("Runtime.enable")
    cdp.send("Page.enable")
    cdp.send("Page.navigate", {"url": "http://127.0.0.1:8000/"})
    for _ in range(80):
        if cdp.evaluate("document.readyState") == "complete":
            break
        time.sleep(0.2)

    # 清掉该浏览器 profile 里的旧对话，保证每次测试都从空白会话开始。
    cdp.evaluate("localStorage.clear()")
    cdp.send("Page.reload", {"ignoreCache": True})
    for _ in range(80):
        if cdp.evaluate("document.readyState") == "complete":
            break
        time.sleep(0.2)

    cdp.evaluate(
        "(() => {"
        "  const input = document.querySelector('#messageInput');"
        "  const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;"
        "  setter.call(input, " + json.dumps(args.question, ensure_ascii=False) + ");"
        "  input.dispatchEvent(new Event('input', { bubbles: true }));"
        "  document.querySelector('#sendBtn').click();"
        "  return true;"
        "})()"
    )

    deadline = time.time() + args.timeout
    final_state = None
    while time.time() < deadline:
        time.sleep(1)
        raw = cdp.evaluate(
            "JSON.stringify((() => {"
            "  const m = document.querySelector('.msg-assistant');"
            "  if (!m) return {exists:false};"
            "  return {"
            "    exists: true, done: m.classList.contains('done'), streaming: m.classList.contains('streaming'),"
            "    answer: m.querySelector('[data-role=answer]')?.innerText || '',"
            "    trace: [...m.querySelectorAll('.trace-item')].map(x => ({"
            "      tool: x.querySelector('.trace-tool')?.innerText || '',"
            "      arg: x.querySelector('.trace-arg')?.innerText || '',"
            "      result: x.querySelector('.trace-result')?.innerText || '',"
            "      pending: x.classList.contains('pending'), error: x.classList.contains('error')"
            "    })),"
            "    sources: [...m.querySelectorAll('.source-card')].map(x => ({"
            "      id: x.querySelector('.source-id')?.innerText || '',"
            "      title: x.querySelector('.source-card-title')?.innerText || '',"
            "      href: x.getAttribute('href') || ''"
            "    })),"
            "    citations: m.querySelectorAll('.citation').length,"
            "    error: m.querySelector('.assistant-error')?.innerText || '',"
            "    usage: m.querySelector('[data-role=usage]')?.innerText || ''"
            "  };"
            "})())"
        )
        if raw:
            final_state = json.loads(raw)
            if final_state.get("done"):
                break

    if not final_state:
        final_state = {"exists": False}

    cdp.evaluate("document.querySelector('.msg-assistant')?.scrollIntoView({block:'start'})")
    time.sleep(0.4)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    shot = cdp.send("Page.captureScreenshot", {"format": "png"})
    (outdir / "ui-agent-answer.png").write_bytes(base64.b64decode(shot["data"]))
    cdp.evaluate("document.querySelector('#chatScroll').scrollTop = document.querySelector('#chatScroll').scrollHeight")
    time.sleep(0.4)
    shot2 = cdp.send("Page.captureScreenshot", {"format": "png"})
    (outdir / "ui-agent-sources.png").write_bytes(base64.b64decode(shot2["data"]))

    result = {
        "state": final_state,
        "page_errors": cdp.page_errors,
        "screenshot": str(outdir / "ui-agent-answer.png"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    cdp.close()


if __name__ == "__main__":
    main()
