import httpx
import respx
import pytest
import json
from hanc_test.client import chat
from hanc_test.config import PROVIDERS

URL = PROVIDERS["mock"].base_url + "/chat/completions"
@respx.mock
def test_request_contraction():
    route = respx.post(URL).mock(return_value=httpx.Response(200,json =
    {
        "model":"server-side-model",
        "choices":[
            {
                "message":
                    {
                        "role":"assistant",
                        "content":"ok"
                    }
            }
        ]
    }))
    chat(PROVIDERS["mock"],"hi",backoff = 0,jitter = 0)
    req = route.calls[0].request
    assert req.headers["Authorization"] == "Bearer no-key-required"
    assert req.headers["Content-Type"] == "application/json"
    body = json.loads(req.content)
    assert body["model"] == "mock-model"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert route.call_count == 1

@respx.mock
def test_contract_validation_error():
    route = respx.post(URL).mock(return_value=httpx.Response(200,json={"unexpected":1}))
    with pytest.raises(RuntimeError):
        chat(PROVIDERS["mock"],"hi",backoff = 0)

@respx.mock
def test_404_not_retryable_error():
    route = respx.post(URL).mock(return_value=httpx.Response(404,json={}))
    with pytest.raises(httpx.HTTPStatusError):
        chat(PROVIDERS["mock"],"hi",backoff = 0)
    req = route.calls[0].request

@respx.mock
def test_retryable_and_success():
    route = respx.post(URL).mock(side_effect=[
        httpx.Response(429,json={}),
        httpx.Response(200,json={
        "model":"m",
        "choices":[
            {
                "message":
                    {
                        "role":"assistant",
                        "content":"ok"
                    }
            }
        ]
    })
    ])
    content,attempt = chat(PROVIDERS["mock"],"hi",backoff = 0)
    assert (content,attempt,route.call_count) == ("ok",2,2)