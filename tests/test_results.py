from codebot.results import ToolResult


def test_success_and_fail():
    assert ToolResult.success("done").ok is True
    assert ToolResult.fail("boom").ok is False


def test_agent_text_truncation():
    r = ToolResult.success("A" * 100)
    out = r.to_agent_text(max_chars=10)
    assert out.startswith("AAAAAAAAAA")
    assert "truncated" in out


def test_fail_renders_error():
    assert ToolResult.fail("nope").to_agent_text(1000) == "Failed: nope"
