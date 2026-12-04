import httpx
import pytest

def ok_payload(content:str="ok",model:str = "mock_model") ->dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
def fault_payload(code:str="rate_limited_exceeded") ->dict:
    return {"error": {"message": "injected", "type": "rate_limit_error", "code": code}}

@pytest.fixture
def fake_http(mocker):
    def _install(*Statuses):
        state = {"n":0}
        def handler(request):
            i = min(state["n"], len(Statuses)-1)
            state["n"] += 1
            if Statuses[i] == 200:
                #json={"choices": [{"message":{"content":"ok"}}]}
                return httpx.Response(status_code=200, json = ok_payload())
            if Statuses[i] == 429:
                return httpx.Response(Statuses[i], json=fault_payload("insufficient_quota"))
            return httpx.Response(Statuses[i], json=fault_payload())

        real = httpx.Client
        mocker.patch("hanc_test.client.httpx.Client",
                     lambda *a,**kw:real(*a,transport = httpx.MockTransport(handler), **kw))
        return state
    return _install


@pytest.fixture
def fake_http_exception(mocker):
    def _install(*Exceptions):
        state = {"n":0}
        def handler(request):
            i = min(state["n"], len(Exceptions)-1)
            state["n"] += 1
            raise Exceptions[i]
        real = httpx.Client
        mocker.patch("hanc_test.client.httpx.Client",
                     lambda *a,**kw:real(*a,transport=httpx.MockTransport(handler),**kw))
        return state
    return _install


@pytest.fixture(scope="module")
def vcr_config():
    return {
        "filter_headers": ["authorization","x-api-key"], # 脱敏
        "match_on": ["uri","method","body"], # 匹配规则
        "record_mode": "once" # 默认：没带就录，有带就放
    }