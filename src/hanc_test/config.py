import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    name: str
    model:str
    api_key:str
    base_url:str

PROVIDERS = {
    "kimi":Provider(
        "kimi","kimi-k3.1-pro","MOONSHOT_API_KEY","https://api.moonshot.cn/v1"),
    "deepseek":Provider(
        "deepseek","deepseek-flash","DEEPSEEK_API_KEY","https://api.deepseek.com/v1"),
    "openai":Provider(
        "openai","gpt-4o-mini","OPENAI_API_KEY","https://api.openai.com/v1/" ),
    "ollama":Provider(
        "ollama","qwen2.5:1.5b","","http://localhost:11434/v1/"),
        "mock": Provider("mock", "mock-model", "", "http://127.0.0.1:8000/v1")
}
def get_provider(name) -> Provider:
    try:
        return PROVIDERS[name]
    except KeyError:
        provider_str = ",".join(PROVIDERS.keys())
        raise ValueError(f"错误：未知厂商，请选择{provider_str}") from None

def get_provider_api_key(provider:Provider) ->str:
    api_key = "no-key-required"
    if provider.api_key:
        api_key = os.getenv(provider.api_key)
        if not api_key:
            raise RuntimeError(f"错误：厂商{provider.name}的API_KEY未设置环境变量，请检查后重试。")
    return api_key