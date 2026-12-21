"""Opus 5.6 refuses more cryptography and AI-research requests than 5.5 (Anthropic's migration guide,
2026-12-21), and the show covers both. A refusal goes once to Opus 5.5, a permitted fallback model."""
from unittest.mock import MagicMock

from newscaster.llm import claude as claude_mod


def _reply(stop_reason, text=None):
    msg = MagicMock()
    msg.stop_reason = stop_reason
    msg.content = [MagicMock(type="text", text=text)] if text else []
    msg.usage = MagicMock(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return msg


def test_a_refused_request_is_answered_by_opus_5_5(monkeypatch):
    models = []

    def fake_create(client, **kwargs):
        models.append(kwargs["model"])
        return _reply("refusal") if kwargs["model"] == "claude-opus-5-6" else _reply("end_turn", "the story")
    monkeypatch.setattr(claude_mod, "_create_message", fake_create)
    assert claude_mod.claude("Write the encryption story", "claude-opus-5-6", "system") == "the story"
    assert models == ["claude-opus-5-6", "claude-opus-5-5"]
