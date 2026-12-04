import httpx
import pytest
from hanc_test.models import ChatResponse,ErrorResponse
from hanc_test.client import chat,chat_full
from hanc_test.config import PROVIDERS


def test_404_not_retry(fake_http):

    state = fake_http(404)
    with pytest.raises(httpx.HTTPStatusError) as exec_info:
        chat(PROVIDERS["mock"], "hi",backoff=0)
    assert state["n"] == 1
    assert exec_info.value.response.status_code == 404

@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_retryable_then_success(fake_http, status):
    state = fake_http(status, 200)
    _content, attempts = chat(PROVIDERS["mock"], "hi", backoff=0, jitter=0)
    assert attempts == 2
    assert state["n"] == 2
    assert _content == "ok"


@pytest.mark.integration
def test_ollama():
    content, attempts = chat(PROVIDERS["ollama"], "1+1=?", backoff=0)
    assert attempts == 1
    assert content

def test_timeout_retry(fake_http_exception):
    state = fake_http_exception(httpx.ReadTimeout("太慢"))
    with pytest.raises(httpx.ReadTimeout):
        chat(PROVIDERS["mock"], "hi",backoff=0)
    assert state["n"] == 3

def test_retry_fail(fake_http):
    state = fake_http(500)
    with pytest.raises(httpx.HTTPStatusError) as e:
        chat(PROVIDERS["mock"], "hi", backoff=0)
    assert state["n"] == 3
    assert e.value.response.status_code == 500

def test_first_time_success(fake_http):
    state = fake_http(200)
    content,attempt = chat(PROVIDERS["mock"], "hi", backoff=0)
    assert attempt == 1
    assert state["n"] == 1
    assert content == "ok"

def test_429_once_returnd(fake_http):
    state = fake_http(429)
    with pytest.raises(RuntimeError):
        content,attempt = chat(PROVIDERS["mock"], "hi", backoff=0)

def test_usage_returned():
    prect,attempts = chat_full(PROVIDERS["ollama"],"1+1=?",backoff=0.5,jitter=0.2,temperature=0.0)
    assert prect.usage.total_tokens
    assert attempts == 1
