import pytest
import httpx
import hanc_test.cli as cli

def test_unknown_provider_return_2(capsys):
    assert  cli.main(["--provider","nosuch"]) == 2
    assert  "未知厂商" in capsys.readouterr().err

def test_prints_answer(monkeypatch, capsys):
    monkeypatch.setattr(cli, "chat", lambda p, prompt, **kw: ("假答案", 1))
    assert cli.main(["--provider", "mock", "--prompt", "hi"]) == 0
    assert "假答案" in capsys.readouterr().out

def test_print_providers_list(capsys):
    assert cli.main(["--list-providers"]) == 0
    assert "kimi" in capsys.readouterr().out


@pytest.mark.integration
def test_json_output(capsys):
     rnt = cli.main(["--provider","ollama","--prompt","1+1=?","--json"])
     assert "reply" in capsys.readouterr().out
     assert  rnt == 0

def test_return_2(monkeypatch, capsys):
    monkeypatch.delenv("MOONSHOT_API_KEY", raising=False)
    assert cli.main(["--provider","kimi","--prompt","1+1=?"]) == 2
    assert "kimi" in capsys.readouterr().err
    assert capsys.readouterr().out == ""

def test_return_1(fake_http,capsys):
    fake_http(404)
    assert cli.main(["--provider","mock","--prompt","1+1=?"])==1
    assert "失败" in capsys.readouterr().err
    assert capsys.readouterr().out == ""
