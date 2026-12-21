import os

from agent.config import Settings, load_dotenv


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("DEMO_AGENT_X=from_file\nDEMO_AGENT_Y='quoted value'\n", encoding="utf-8")
    monkeypatch.delenv("DEMO_AGENT_X", raising=False)
    monkeypatch.delenv("DEMO_AGENT_Y", raising=False)
    load_dotenv(env_file)
    assert os.getenv("DEMO_AGENT_X") == "from_file"
    assert os.getenv("DEMO_AGENT_Y") == "quoted value"
    monkeypatch.setenv("DEMO_AGENT_X", "from_env")
    load_dotenv(env_file)
    assert os.getenv("DEMO_AGENT_X") == "from_env"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    monkeypatch.setenv("LLM_EXTRA_HEADERS", '{"X-Test":"1"}')
    monkeypatch.setenv("SEARCH_PROVIDER", "bing")
    monkeypatch.setenv("MAX_AGENT_STEPS", "12")
    s = Settings.from_env()
    assert s.llm_ready is True
    assert s.llm_model == "demo-model"
    assert s.llm_extra_headers == {"X-Test": "1"}
    assert s.search_provider == "bing"
    assert s.max_agent_steps == 12


def test_invalid_extra_headers_raise_value_error(monkeypatch):
    monkeypatch.setenv("LLM_EXTRA_HEADERS", "not-json")
    try:
        Settings.from_env()
    except ValueError as e:
        assert "JSON" in str(e)
    else:
        raise AssertionError("应当抛出 ValueError")
