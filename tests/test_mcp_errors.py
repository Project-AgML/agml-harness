import os


def test_tool_exception_reaches_the_agent_as_its_message(tmp_path, monkeypatch):
    monkeypatch.delenv("AGML_RUN_DIR", raising=False)
    from agml_agent import mcp_server as m
    bad = tmp_path / "card.yaml"
    bad.write_text("identity:\n  form: tillering grass (Poaceae): a crown\n  x: [\n")
    r = m.validate_card(str(bad), vocab_dir="cards/vocab", check_quotes=False)
    assert r["ok"] is False and "not valid YAML" in r["errors"][0]
    r = m.validate_card(str(tmp_path / "missing.yaml"), vocab_dir="cards/vocab", check_quotes=False)
    assert r["ok"] is False and "FileNotFoundError" in r["error"]   # returned, not raised
