"""项目冒烟测试。

用法：
    python scripts/smoke_test.py
    python scripts/smoke_test.py --agent "今天北京天气怎么样？"

普通模式只检查：Flask 健康接口、首页、搜索引擎、官方网页正文读取。
加 --agent 会真实调用一次模型和工具（会消耗 API 额度）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search_client import SearchClient  # noqa: E402


def check_web(base_url: str) -> None:
    health = requests.get(f"{base_url}/api/health", timeout=10)
    health.raise_for_status()
    data = health.json()
    assert data.get("key_configured"), "服务端没有配置 DEEPSEEK_API_KEY"
    assert data.get("model") == "DeepSeek-V4.1-Flash", f"模型配置异常: {data.get('model')}"
    index = requests.get(f"{base_url}/", timeout=10)
    index.raise_for_status()
    assert "DeepSearch" in index.text
    print("[OK] Web health:", json.dumps(data, ensure_ascii=False))


def check_search_and_fetch() -> None:
    client = SearchClient()
    results = client.search("DeepSeek V4.1 Flash 更新", count=5)
    assert results and any("deepseek" in item["url"].lower() for item in results)
    print(f"[OK] Search: {len(results)} results, top = {results[0]['title'][:60]}")
    page = client.fetch("https://api-docs.deepseek.com/zh-cn/news/news261214/")
    assert "DeepSeek" in page.title and len(page.content) > 100
    print(f"[OK] Fetch: {page.title[:60]} ({len(page.content)} chars)")


def check_agent(base_url: str, question: str) -> None:
    response = requests.post(
        f"{base_url}/api/chat",
        json={"message": question, "history": []},
        stream=True,
        timeout=240,
    )
    response.raise_for_status()
    answer = ""
    done = None
    tools = 0
    for raw_line in response.iter_lines(decode_unicode=False):
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        event = json.loads(line[5:].strip())
        if event.get("type") == "tool_call":
            tools += 1
        elif event.get("type") == "delta":
            answer += event.get("text", "")
        elif event.get("type") == "done":
            done = event
            answer = event.get("answer") or answer
        elif event.get("type") == "error":
            raise AssertionError(event.get("message"))
    assert done is not None, "没有收到 done 事件"
    assert answer.strip(), "最终回答为空"
    assert tools >= 1, "该问题应触发工具调用"
    print(f"[OK] Agent: tools={tools}, citations={len(done.get('sources', []))}, chars={len(answer)}")
    print("     " + answer[:220].replace("\n", " "))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--agent", default="")
    args = parser.parse_args()
    check_web(args.base_url)
    check_search_and_fetch()
    if args.agent:
        check_agent(args.base_url, args.agent)
    print("\nAll smoke checks passed.")


if __name__ == "__main__":
    main()
