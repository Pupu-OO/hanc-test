
import random
import time

import pytest
from pydantic import ValidationError
from hanc_test.models import ChatResponse,ErrorResponse
import httpx

from hanc_test.config import Provider, get_provider_api_key

RETRY_STATUS  = {408,429,500,502,503,504}
QUOTA_CODES = {"insufficient_quota","billing_hard_limit_reached"}
# def post_with_retry(client,payload,max_attempts=3,sleeper:Callable[[float],None]=time.sleep,jitter=0.2):
# 后面重试等待时间为：sleeper(2 **(attempt-1) + random.random() * jitter)
# 当sleeper = lamdba _:None时，无需等待

def post_with_retry(client,payload,max_attempts=3,
                    backoff:float=1.0,jitter = 0.2) ->tuple[httpx.Response,int]:
    #backoff：重试等待的基本节奏  jitter：重试等待的随机抖动
    last = None
    for attempt in range(1,max_attempts+1):
        try:
            resp = client.post("/chat/completions",json=payload, timeout=100)
        except httpx.TransportError as exc:
            last = exc

        else:
            if resp.status_code in RETRY_STATUS:
                try:
                    err = ErrorResponse.model_validate(resp.json())
                except Exception:
                    err = None
                if err and err.error.code in QUOTA_CODES:
                    raise RuntimeError(f"配额耗尽，重试无效：{err.error.message}")

                last = httpx.HTTPStatusError("retryable",request=resp.request,response=resp)
            else:
                if resp.status_code >= 400:
                    print(f"kimi_404:[{resp.status_code}] {resp.text[:500]}")
                resp.raise_for_status()   # 4xx：在这里扔，进 except，但立即上抛不重试
                return resp,attempt       # 只有 2xx才走得到
        if attempt < max_attempts:
            time.sleep(backoff * 2 **(attempt-1) + random.random() * jitter)
    raise last

def chat(provider:Provider,prompt:str,backoff=1.0,jitter=0.2,
         temperature=0.0,seed=None,max_tokens=None) -> tuple[str,int]:

    precontent,attemps = chat_full(provider,prompt,backoff,jitter,temperature,seed,max_tokens)
    finalcontent = precontent.text

    return finalcontent,attemps



def chat_full(provider:Provider,prompt:str,backoff:float,jitter:float,
              temperature=0.0,seed=None,max_tokens= None) ->tuple[ChatResponse,int]:
    api_key = get_provider_api_key(provider)
    with httpx.Client(
        base_url=provider.base_url,
        headers={"Authorization": f"Bearer {api_key}"},
    ) as client:
        payload = {
            "model": provider.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if provider.name == "kimi":
            payload["reasoning_effort"] = "low"
        else:
            payload["temperature"] = temperature
            if seed is not None:
                payload["seed"] = seed
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        resp, attempts = post_with_retry(
            client, payload, backoff=backoff, jitter=jitter
        )
        # content = resp.json()["choices"][0]["message"]["content"]
        try:
            precontent = ChatResponse.model_validate(resp.json())
        except ValidationError as exc:
            raise RuntimeError(f"响应不符合契约：{exc}") from exc

    return precontent, attempts
    






