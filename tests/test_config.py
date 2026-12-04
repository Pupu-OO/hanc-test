import pytest

from hanc_test.config import PROVIDERS, get_provider, get_provider_api_key


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("MOONSHOT_API_KEY", "sk-test-123")
    assert get_provider_api_key(PROVIDERS["kimi"]) == "sk-test-123"

def test_api_key_missing_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="API_KEY"):
        get_provider_api_key(PROVIDERS["openai"])

def test_mock_and_ollama_need_no_keys():
    assert get_provider_api_key(PROVIDERS["ollama"]) == "no-key-required"

def test_get_provider_name():
    with pytest.raises(ValueError) :
        get_provider("nosuch")

def test_get_provider_happy():
    p = get_provider("mock")
    assert p.name == "mock"
    assert p.base_url.startswith("http")