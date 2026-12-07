"""Stories left out of the roundup (UNVERIFIED) must not become audience memory."""
import json
from unittest.mock import patch

import newscaster.pipeline as pipeline
from newscaster.scrapers.topic_finder import TopicFinderResult


def test_unverified_side_story_is_not_recorded_as_learned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ledger = {"arcs": {
        "aired_arc": {"episodes": [{"date": "2026_09_24", "coverage": "side", "coverage_slot": 1}]},
    }}
    tf = TopicFinderResult(topics=[], overview="", follow_up_prompt_text="", challenging_follow_up_prompt_text="",
                           arc_context=[], ledger=ledger, side_story_briefs=[
                               ("Trump threatens to annihilate Iran", "UNVERIFIED: Source-hunter research did not return accepted current evidence."),
                               ("Aired story", "FINDINGS: something real happened."),
                           ])
    prompts, updates = [], []
    def fake_llm(prompt, **kw):
        prompts.append(prompt)
        return json.dumps([{"learned": ["something real happened"]}])
    with patch.object(pipeline, "get_llm_response", side_effect=fake_llm), \
         patch.object(pipeline, "update_audience_learned", side_effect=lambda *a: updates.append(a)), \
         patch.object(pipeline, "save_ledger"):
        pipeline._extract_audience_learned("2026_09_24", tf)
    assert prompts and "annihilate" not in prompts[-1] and "Aired story" in prompts[-1]
    assert updates == [(ledger, "aired_arc", "2026_09_24", 1, ["something real happened"], "something real happened")]


def _run_side_extraction(tmp_path, monkeypatch, reply):
    """One roundup story on an arc that already led; returns (prompt seen, stored audience_state)."""
    monkeypatch.chdir(tmp_path)
    ledger = {"arcs": {"led_arc": {
        "audience_state": "Anthropic published a lattice attack paper on Dec 1.",
        "episodes": [{"date": "2026_12_01", "coverage": "main", "coverage_slot": 0},
                     {"date": "2026_12_07", "coverage": "side", "coverage_slot": 0}],
    }}}
    tf = TopicFinderResult(topics=[], overview="", follow_up_prompt_text="", challenging_follow_up_prompt_text="",
                           arc_context=[], ledger=ledger,
                           side_story_briefs=[("Labs issue joint statement", "FINDINGS: NIST timeline.")])
    prompts = []
    def fake_llm(prompt, **kw):
        prompts.append(prompt)
        return json.dumps([reply])
    with patch.object(pipeline, "get_llm_response", side_effect=fake_llm), patch.object(pipeline, "save_ledger"):
        pipeline._extract_audience_learned("2026_12_07", tf)
    return prompts[-1], ledger["arcs"]["led_arc"]["audience_state"]


def test_a_roundup_mention_adds_to_what_listeners_knew(tmp_path, monkeypatch):
    # 2026-12-07: a roundup mention replaced the 30 facts of the Dec 1 lead with its own 12.
    prompt, state = _run_side_extraction(tmp_path, monkeypatch, {
        "learned": ["NIST plans a faster timeline"],
        "state": "Anthropic published a lattice attack paper on Dec 1; NIST plans a faster timeline."})
    assert "lattice attack paper" in prompt
    assert state == "Anthropic published a lattice attack paper on Dec 1; NIST plans a faster timeline."


def test_without_a_merged_summary_the_earlier_knowledge_is_kept(tmp_path, monkeypatch):
    _prompt, state = _run_side_extraction(tmp_path, monkeypatch, {"learned": ["NIST plans a faster timeline"]})
    assert "lattice attack paper" in state and "NIST plans a faster timeline" in state
