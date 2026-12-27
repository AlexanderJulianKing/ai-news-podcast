"""Research controller on Claude Sonnet 5.6 (trial from 2026-12-27): only the controller moves;
the other "routine" jobs stay on Opus."""
from newscaster import config as cfg
from newscaster import research_agent
from newscaster.llm import claude as claude_mod
from newscaster.llm import router


def test_controller_round_asks_sonnet_at_medium(monkeypatch):
    modes = []

    def fake_llm(prompt, system_prompt=None, mode=None, **kw):
        modes.append(mode)
        return '{"status": "done", "reason": "enough", "confidence": "high"}'
    monkeypatch.setattr(research_agent, "get_llm_response", fake_llm)
    state = {"topic": "t", "formatted_date": "d", "iterations": 0, "max_iterations": 3,
             "min_iterations": 0, "summary_prompt": "", "articles": []}
    research_agent._controller_node(state)
    assert modes == ["controller"]

    spec = router._select_primary("controller", False, False)
    assert spec["provider"] == "anthropic" and spec["model"] == "claude-sonnet-5-6"
    assert spec["effort"] == "medium"
    assert router._select_primary("routine", False, False)["model"] == cfg.HEAVY_MODEL


def test_sonnet_5_6_is_priced_at_half_opus():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    cost = (claude_mod._usage_to_dict(usage, "claude-sonnet-5-6") or {}).get("estimated_cost_usd")
    assert cost is not None and abs(cost - 3.00) < 1e-6
