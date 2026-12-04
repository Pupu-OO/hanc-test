import pytest
from hanc_test.client import chat
from hanc_test.config import PROVIDERS

@pytest.mark.vcr
def test_vcr():
    content,attempt = chat(PROVIDERS["ollama"], "1+1 = ?", backoff=0)
    assert  attempt == 1
    assert  content
