from fastapi.testclient import TestClient

import server
from agent.config import Settings


def _client(monkeypatch, settings=None):
    # 测试不依赖外部 Key：固定成未配置模型的状态
    monkeypatch.setattr(server, "get_settings", lambda: settings or Settings())
    return TestClient(server.app)


def test_health_meta_static(monkeypatch):
    with _client(monkeypatch) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["ok"] is True
        assert health.json()["llm_configured"] is False
        meta = client.get("/api/meta")
        body = meta.json()
        assert {t["name"] for t in body["tools"]} == {"web_search", "open_url", "query_kg"}
        assert len(body["examples"]) >= 4
        page = client.get("/")
        assert page.status_code == 200 and "观潮研究" in page.text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/style.css").status_code == 200


def test_chat_without_llm_returns_sse_error(monkeypatch):
    with _client(monkeypatch) as client:
        resp = client.post("/api/chat", json={"question": "海康威视 2025 年报"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert "no_llm" in resp.text
        assert "LLM_API_KEY" in resp.text


def test_direct_search_endpoint_does_not_need_llm(monkeypatch):
    def fake_search(ctx, query, max_results=5, site=""):
        src = ctx.register_web("https://example.com/a", title="示例", snippet="摘要")
        return {
            "ok": True, "error_type": None, "latency_ms": 5,
            "content": f"【联网搜索】[{src.id}] 示例",
            "data": {"provider": "fake", "results": [{"source_id": src.id, "title": "示例",
                                                        "url": "https://example.com/a",
                                                        "snippet": "摘要"}]},
        }

    monkeypatch.setattr(server.search, "web_search", fake_search)
    with _client(monkeypatch) as client:
        resp = client.post("/api/search", json={"query": "测试"})
        body = resp.json()
        assert body["ok"] is True
        assert body["data"]["provider"] == "fake"
        assert body["data"]["results"][0]["source_id"] == "S1"


def test_session_store_busy_reset_and_finish():
    store = server.SessionStore()
    s, busy = store.begin("conv-1")
    assert s.id == "conv-1" and busy is False
    again, busy_again = store.begin("conv-1")
    assert busy_again is True and again is s
    assert store.reset("conv-1") is False
    store.finish("conv-1")
    third, busy_third = store.begin("conv-1")
    assert busy_third is False and third is s
    store.finish("conv-1")
    assert store.reset("conv-1") is True
    assert store.get("conv-1").history == []
    assert store.reset("missing") is None


def test_empty_query_is_rejected(monkeypatch):
    with _client(monkeypatch) as client:
        resp = client.post("/api/search", json={"query": "   "})
        assert resp.json()["ok"] is False
        assert resp.json()["error_type"] == "bad_args"
        chat = client.post("/api/chat", json={"question": "  "})
        assert "bad_request" in chat.text
