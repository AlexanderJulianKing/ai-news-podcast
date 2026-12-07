"""Sunday opinion section (2026-10-23).

On Sunday mornings one opinion piece, read by its own voice (Gemini TTS, Schedar),
replaces the two main stories; the roundup follows. A once-in-years story keeps the
normal show. Alex's specs: it takes a side, any topic, between one and two main
stories long, and it must not sound AI-written (see the banned list in opinion.py).
"""
import json
import sys
import types
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

try:                                       # broken on the Mac (protobuf mismatch), fine on the Pi
    from google.cloud import texttospeech  # noqa: F401
except Exception:
    import google.cloud
    _stub = types.ModuleType("google.cloud.texttospeech")
    google.cloud.texttospeech = _stub
    sys.modules["google.cloud.texttospeech"] = _stub

from newscaster import edition, opinion, pipeline, review
from newscaster.audio import gemini_tts, tts
from newscaster.scrapers.topic_finder import TopicFinderResult

SUN, SAT = date(2026, 10, 25), date(2026, 10, 24)


def test_opinion_runs_on_sunday_mornings_only(monkeypatch):
    monkeypatch.setattr(opinion._config, "OPINION_SUNDAY_ENABLED", True)
    assert opinion.is_opinion_day(SUN, edition.MORNING)
    assert not opinion.is_opinion_day(SAT, edition.MORNING)
    assert not opinion.is_opinion_day(SUN, edition.EVENING)
    monkeypatch.setattr(opinion._config, "OPINION_SUNDAY_ENABLED", False)
    assert not opinion.is_opinion_day(SUN, edition.MORNING)


def test_a_once_in_years_story_keeps_the_normal_show():
    with patch.object(opinion, "get_llm_response", return_value="OVERRIDE: NO\nREASON: an ordinary news day"):
        assert opinion.breaking_override("Senate passes farm bill", "brief", ["a", "b"]) is False
    with patch.object(opinion, "get_llm_response", return_value="OVERRIDE: YES\nREASON: a head of state was killed"):
        assert opinion.breaking_override("President shot", "brief", ["a"]) is True
    # If the check itself fails, don't risk skipping a huge story: run the normal show.
    with patch.object(opinion, "get_llm_response", side_effect=RuntimeError("down")):
        assert opinion.breaking_override("x", "brief", []) is True


def test_the_main_picks_still_air_in_the_roundup():
    out = opinion.roundup_with_mains(["Big story", "Everyday story"], ["Side one", "Side two"])
    assert out == ["Big story", "Everyday story", "Side one", "Side two"]


def test_gather_completes_with_no_main_stories_on_an_opinion_day(tmp_path, monkeypatch):
    # Without its marker, a gather with zero stories would retry forever (see write_scripts).
    monkeypatch.chdir(tmp_path)
    pipeline._ensure_output_dirs()
    result = TopicFinderResult(topics=[], overview="here are some other headlines: ...",
                               follow_up_prompt_text="", challenging_follow_up_prompt_text="", opinion=True)
    with patch.object(pipeline, "topic_finder", return_value=result), \
         patch.object(pipeline, "_gather_one_topic", side_effect=AssertionError("no main-story research")), \
         patch.object(pipeline, "index_day", return_value=0):
        pipeline.gather_news("October 25, 2026", "2026_10_25")
    assert (tmp_path / "segment_summaries/2026_10_25_GATHER_COMPLETE.flag").exists()
    assert (tmp_path / "output_scripts/2026_10_25_overview.txt").read_text().startswith("here are")


def _fake_llm(prompt, system_prompt=None, mode=None, **_):
    if system_prompt == opinion.PITCH_PROMPT:
        return json.dumps({"candidates": [{"topic": "Antibiotics", "claim": "Pay for readiness.",
                                           "why_new": "x", "style": "off the news cycle"}],
                           "chosen": 0, "questions": ["How many US deaths from resistant infections?"]})
    if system_prompt == opinion.GAPS_PROMPT:
        return json.dumps({"claim": "Pay for readiness, not doses.", "questions": ["What does PASTEUR pay?"]})
    if system_prompt == opinion.WRITER_PROMPT:
        body = ("If you work in an office, there's a red cabinet down the hall. " * 40 + "\n\n"
                + "Here is my argument. We pay by the dose. " * 30 + "\n\n"
                + "The CDC counts more than thirty-five thousand deaths a year. "
                + "Hospitals keep the newest drugs locked away. " * 40)
        return f"TITLE: Pay for antibiotics like a fire department\nTEASER: Why we should pay drugmakers to wait.\nSCRIPT:\n{body}"
    if system_prompt == opinion.REVIEWER_PROMPT:
        return json.dumps({"notes": []})
    if system_prompt == opinion.REVISE_PROMPT:
        return prompt.split("SCRIPT:\n", 1)[1].replace("Here is my argument. ", "")
    if system_prompt == opinion.EDITOR_PROMPT:
        assert mode == "opinion_editor" and "1. FLAG: thirty-five thousand" in prompt and "more than 35,000 people die" in prompt
        draft = prompt.split("DRAFT:\n", 1)[1].split("\n\nEVIDENCE:\n", 1)[0]
        fixed = draft.replace("The CDC counts more than thirty-five thousand deaths a year",
                              "The CDC counts tens of thousands of deaths a year")
        return f"SCRIPT:\n{fixed}\nCHANGES:\n- flag 1: real | more than 35,000 people die | rounded the figure"
    if opinion.SOURCING_PROMPT in prompt:                      # the sentence ruling (its task follows the sources)
        assert "1. FLAG: thirty-five thousand" in prompt and "more than 35,000 people die" in prompt
        assert "2. FLAG" not in prompt
        return json.dumps({"verdicts": [{"flag": 1, "verdict": "fix",
                                         "find": "The CDC counts more than thirty-five thousand deaths a year",
                                         "replace": "The CDC counts tens of thousands of deaths a year",
                                         "quote": "more than 35,000 people die"}]})
    raise AssertionError(f"unexpected prompt: {system_prompt[:60]}")


def _fake_research(question, formatted_date):
    return {"status": "success", "answer": 'FINDINGS:\n- "more than 35,000 people die" [https://www.cdc.gov/x]',
            "sources": [{"title": "CDC page", "url": "https://www.cdc.gov/x", "excerpt": "more than 35,000 people die"}],
            "metadata": {}}


def test_the_writer_leaves_a_script_the_voices_and_the_fact_check_can_use(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pipeline._ensure_output_dirs()
    checked = {}

    def fake_faithfulness(script, evidence):
        checked["evidence"] = evidence
        return ["FLAG: thirty-five thousand deaths a year — not in the quote's wording"] if "thirty-five" in script else []
    # (the check runs twice and the identical flags are merged into one)
    with patch.object(opinion, "get_llm_response", side_effect=_fake_llm), \
         patch.object(review, "get_llm_response", side_effect=_fake_llm), \
         patch.object(opinion, "research_with_tools", side_effect=_fake_research), \
         patch.object(opinion, "faithfulness_flags", side_effect=fake_faithfulness):
        opinion.write_opinion("2026_10_25", "October 25, 2026")
    lines = [l for l in (tmp_path / "output_scripts/2026_10_25_segment_0.txt").read_text().split("\n") if l.strip()]
    assert lines[0].startswith("Grace:") and "opinion" in lines[0].lower()
    assert "doesn't necessarily reflect the views of Alex" in lines[0]    # Alex's disclaimer, read by Grace
    assert lines[0].endswith("of this program.")                    # no second summary: the intro already gave one
    assert len(lines) > 2 and all(l.startswith("Opinion: ") for l in lines[1:])
    assert not opinion.banned_phrases("\n".join(lines[1:]))        # the "Here is my argument" tic was rewritten
    assert "thirty-five" not in "\n".join(lines)                    # a claim the self-check flagged was fixed
    assert "more than 35,000 people die" in checked["evidence"]      # ...checked against the writer's own quotes
    corpus = review.build_segment_corpus("2026_10_25", 0)          # the fact check sees every source, labeled
    assert "SOURCE: CDC page — https://www.cdc.gov/x" in corpus and "35,000 people die" in corpus
    assert (tmp_path / "episode_titles/2026_10_25.txt").read_text() == "Opinion: Pay for antibiotics like a fire department"
    history = json.loads((tmp_path / opinion._config.OPINION_HISTORY_PATH).read_text())
    assert history[-1]["key"] == "2026_10_25" and "readiness" in history[-1]["claim"]


def test_a_line_with_colons_is_spoken_whole_by_its_voice():
    voices = ["Grace", "Ethan", "Opinion"]
    assert tts.split_speaker("Opinion: the act has a name only Congress could love: PASTEUR.", voices, "Grace") == \
        ("Opinion", "the act has a name only Congress could love: PASTEUR.")
    assert tts.split_speaker("Note: this line has no speaker.", voices, "Ethan") == ("Ethan", "Note: this line has no speaker.")


def test_gemini_audio_is_read_as_a_wav_file_not_as_raw_samples():
    # 2026-10-23: Gemini 3.8 TTS returns a whole WAV file: a 36-byte header, the samples, then a 6 KB
    # "C2PA" content-credentials block. Read as raw samples, the header aired as a click and the
    # C2PA block as a ~125 ms burst of noise at the end of every paragraph; Alex heard both.
    import io, struct, wave as wavemod
    samples = (np.sin(np.arange(2400) / 10) * 8000).astype("<i2")
    buf = io.BytesIO()
    with wavemod.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(samples.tobytes())
    c2pa = b"C2PA" + struct.pack("<I", 6064) + bytes(range(256)) * 23 + bytes(176)
    data = bytearray(buf.getvalue() + c2pa)
    data[4:8] = struct.pack("<I", len(data) - 8)
    x, rate = gemini_tts.decode(bytes(data), "audio/wav")
    assert rate == 24000 and len(x) == len(samples)
    np.testing.assert_allclose(x, samples / 32768)
    raw, rate = gemini_tts.decode(samples.tobytes(), "audio/L16;codec=pcm;rate=24000")
    assert rate == 24000 and len(raw) == len(samples)


_WATANABE = ("In a federal detention center in Hawaii, a man named Watanabe came out of a gang fight with his back badly "
             "hurt. He told the officer on duty, a man named Nielsen, that the pain was a ten out of ten, and he asked to "
             "go to a hospital. By Watanabe's account, Nielsen said he wasn't going anywhere and told him to stop being a cry baby.")


def test_the_voice_check_rejects_added_words_and_accepts_spoken_numbers():
    # 2026-11-15: the voice added "So, Watanabe filed a complaint." and it aired; the old check scored it 0.91 (pass)
    aired = _WATANABE.replace("a cry baby.", "a crybaby. So, Watanabe filed a complaint.")
    assert not gemini_tts.check_transcript(_WATANABE, aired)[0]
    assert not gemini_tts.check_transcript(_WATANABE, _WATANABE + " " + _WATANABE)[0]      # read twice
    assert gemini_tts.check_transcript(_WATANABE, _WATANABE.replace("cry baby", "crybaby"))[0]
    spoken = "Governments paid about ninety-nine point nine eight percent of the money in twenty twenty-four."
    assert gemini_tts.check_transcript(spoken, "Governments paid about 99.98% of the money in 2024.")[0]


def test_an_opinion_sunday_indexes_the_pieces_research(tmp_path, monkeypatch):
    # The day's index runs during gather, before the piece is researched: Sunday research never reached it
    monkeypatch.chdir(tmp_path)
    pipeline._ensure_output_dirs()
    with patch.object(opinion, "write_opinion", return_value={"title": "T", "teaser": "t"}), \
         patch.object(pipeline, "index_day", return_value=12) as index_day, \
         patch.object(pipeline, "get_daily_temp", return_value="sunny"), \
         patch.object(pipeline, "opinion_intro", return_value=("i1", "i2")):
        pipeline.write_opinion_scripts("November 15, 2026", "2026_11_15", "November 15")
    index_day.assert_called_once_with("2026_11_15")


def test_opinion_voice_falls_back_to_chirp_schedar_when_gemini_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    asked = {}

    class Client:
        def synthesize_speech(self, input, voice, audio_config):
            asked["voice"] = voice.name
            raise RuntimeError("stop here")       # the voice choice is all this test needs

    fake = SimpleNamespace(
        TextToSpeechClient=lambda: Client(), SynthesisInput=lambda text: text,
        VoiceSelectionParams=lambda language_code, name: SimpleNamespace(name=name),
        AudioConfig=lambda **k: k, AudioEncoding=SimpleNamespace(LINEAR16="LINEAR16"))
    monkeypatch.setattr(tts, "texttospeech", fake)
    class Stop(Exception):
        pass

    def stop(seconds):
        raise Stop                                # ends google_speak's retry loop
    monkeypatch.setattr(tts.time, "sleep", stop)
    with patch.object(gemini_tts, "speak", side_effect=RuntimeError("Gemini down")):
        with pytest.raises(Stop):
            tts.google_speak("Opinion", "Hello there.", str(tmp_path / "x.wav"))
    assert asked["voice"] == "en-US-Chirp3-HD-Schedar"


def test_the_fact_check_sees_the_relevant_evidence_when_the_sources_run_long():
    # 2026-10-23 rehearsal: the opinion evidence was 188,000 characters and the faithfulness pass
    # kept only the first 160,000, so it flagged a CalMatters figure that was in the cut-off part.
    filler = "\n\n".join(f"SOURCE: Page {i} — https://example.com/{i}\n" + "Weather and sports notes. " * 140
                         for i in range(60))
    corpus = filler + "\n\nSOURCE: CalMatters — https://calmatters.org/x\nA 7% second mortgage could add $1,000 a month."
    assert len(corpus) > 160000
    seen = {}
    with patch.object(review, "_ask_for_flags", side_effect=lambda label, prompt, *a: seen.setdefault("p", prompt) and []):
        review.faithfulness_flags("CalMatters says a second mortgage could add a thousand dollars a month.", corpus)
    assert "could add $1,000 a month" in seen["p"] and len(seen["p"]) < 170000


def test_a_fix_that_would_leave_a_sentence_fragment_is_skipped(monkeypatch):
    monkeypatch.setattr(opinion._config, "OPINION_EDITOR_ENABLED", False)    # this tests the fallback ruling
    script = "The caps are highest where permits are slowest. Prices rose."
    reply = json.dumps({"verdicts": [{"flag": 1, "verdict": "fix", "find": "where permits are", "replace": "in big counties"}]})
    with patch.object(opinion, "faithfulness_flags", return_value=["FLAG: permits — unsupported"]), \
         patch.object(review, "get_llm_response", return_value=reply):
        out, audit = opinion.self_check(script, "evidence")
    assert out == script and len(audit["skipped"]) == 1


# 2026-11-09: the self-check used to swap single sentences for quote-backed wording, one flag at a time,
# and Opus ruled "fix" on about 85% of flags. On Nov 8 that hedged the thesis and said one idea three
# times. Replayed on three Sundays, a whole-piece editor at extra-high effort fixed 9 of 11 real errors,
# left most false alarms alone and caught three errors that had aired (benchmarks/opinion_editor/).
DRAFT = ("Morgan County voted almost nine to one. Price works like weather. The auction sets one price.\n\n"
         "Commissions hold the power to change that price. You can't zone the weather.")
EDITED = ("Morgan County voted about seven to one. Price works like weather. The auction sets one price.\n\n"
          "Commissions hold the tools that reach that price. Phantom demand leaves before the auction sees it.")


def _editor_reply(script):
    return f"SCRIPT:\n{script}\nCHANGES:\n- flag 1: real | quote | fixed\n- flag 2: not an error | supported"


def test_the_editor_rewrites_the_piece_whole_with_every_flag_in_view():
    flags = ["FLAG: \u201cCommissions hold the power to change that price\u201d \u2014 the source says they don't set it",
             "FLAG: \u201cThe auction sets one price\u201d \u2014 prices vary by zone"]
    calls = []

    def editor(prompt, system_prompt=None, mode=None, **_):
        calls.append((prompt, system_prompt, mode))
        return _editor_reply(EDITED)
    with patch.object(opinion, "faithfulness_flags", side_effect=lambda s, e: flags if s == DRAFT else []), \
         patch.object(opinion, "get_llm_response", side_effect=editor), \
         patch.object(review, "get_llm_response", side_effect=AssertionError("no sentence-swap ruling")):
        out, audit = opinion.self_check(DRAFT, "evidence", claim="Commissions, not towns")
    assert out == EDITED
    prompt, system, mode = calls[0]
    assert len(calls) == 1 and system == opinion.EDITOR_PROMPT and mode == "opinion_editor"
    assert "1. FLAG: \u201cCommissions" in prompt and "2. FLAG: \u201cThe auction" in prompt   # all flags in one call
    assert "CLAIM: Commissions, not towns" in prompt and DRAFT in prompt and "evidence" in prompt
    assert audit["editor"] == "whole-piece" and "flag 2: not an error" in audit["changes"]


def test_flags_on_sentences_the_editor_wrote_get_one_more_round():
    first = ["FLAG: \u201cCommissions hold the power to change that price\u201d \u2014 overclaims"]
    after = ["FLAG: \u201cPhantom demand leaves before the auction sees it\u201d \u2014 not in the sources",
             "FLAG: \u201cThe auction sets one price\u201d \u2014 prices vary by zone",    # the writer's, already judged
             "FLAG: \u201cMorgan County voted \u2026 [by] almost nine to one\u201d \u2014 88% is about 7 to 1"]
    final = EDITED.replace("Phantom demand leaves before the auction sees it.", "Less phantom demand reaches the auction.")
    replies, prompts = [_editor_reply(EDITED), _editor_reply(final)], []

    def editor(prompt, system_prompt=None, mode=None, **_):
        prompts.append(prompt)
        return replies[len(prompts) - 1]
    checks = {DRAFT: first, EDITED: after, final: []}
    with patch.object(opinion, "faithfulness_flags", side_effect=lambda s, e: checks[s]), \
         patch.object(opinion, "get_llm_response", side_effect=editor):
        out, audit = opinion.self_check(DRAFT, "evidence")
    assert out == final and len(prompts) == 2
    second_flags = prompts[1].split("FLAGS:\n", 1)[1]
    assert "Phantom demand" in second_flags and "The auction sets one price" not in second_flags
    assert "nine to one" not in second_flags
    assert EDITED in prompts[1]


def test_a_failed_or_mangled_edit_falls_back_to_the_sentence_ruling():
    flags = ["FLAG: \u201cCommissions hold the power to change that price\u201d \u2014 overclaims"]
    ruling = json.dumps({"verdicts": [{"flag": 1, "verdict": "fix", "find": "Commissions hold the power to change that price.",
                                       "replace": "", "quote": ""}]})
    for reply in (RuntimeError("Opus down"), _editor_reply("Morgan County voted."), "no script here"):
        with patch.object(opinion, "faithfulness_flags", return_value=flags), \
             patch.object(opinion, "get_llm_response", side_effect=[reply] if isinstance(reply, Exception) else [reply]), \
             patch.object(review, "get_llm_response", return_value=ruling):
            out, audit = opinion.self_check(DRAFT, "evidence")
        assert "Commissions hold the power" not in out and "almost nine to one" in out   # the ruling's cut, nothing else
        assert audit["editor"] == "sentence-ruling" and audit["editor_failed"]


# --- Review loop (2026-11-15): a fresh reviewer reads the finished piece; the writer answers its notes ---

_PIECE = ("One observer told NPR that only one plaintiff win survived appeal in twenty years.\n\n"
          "Congress should pass the bill.")


def test_the_writer_revises_until_a_fresh_reviewer_finds_nothing_blocking(monkeypatch):
    monkeypatch.setattr(opinion._config, "OPINION_REVIEW_MAX_ROUNDS", 3)
    seen, researched = [], []

    def fake_llm(prompt, system_prompt=None, mode=None, **_):
        if system_prompt == opinion.REVIEWER_PROMPT:
            seen.append(prompt)
            assert "CLAIM" not in prompt                      # the reviewer starts fresh: the piece and the evidence only
            if "One observer" in prompt.split("PIECE:\n", 1)[1]:
                return json.dumps({"notes": [
                    {"n": 1, "severity": "blocking", "quote": "One observer told NPR",
                     "problem": "unnamed source", "suggestion": "name them or cut it"},
                    {"n": 2, "severity": "optional", "quote": "Congress should pass the bill.",
                     "problem": "flat ending", "suggestion": "sharper"}]})
            return json.dumps({"notes": [{"n": 1, "severity": "optional", "quote": "x", "problem": "y", "suggestion": "z"}]})
        if system_prompt == opinion.REVISER_PROMPT:
            if "Professor Jane Roe" not in prompt:
                return "LOOKUPS:\n- Who told NPR that only one Bivens plaintiff win survived appeal in twenty years?"
            return ("SCRIPT:\nProfessor Jane Roe told NPR that only one plaintiff win survived appeal in twenty years.\n\n"
                    "Congress should pass the bill.\nRESPONSES:\n- note 1: fixed | named her\n- note 2: declined | the plain ending fits")
        raise AssertionError(system_prompt[:60])

    def fake_research(question, formatted_date):
        researched.append(question)
        return {"answer": 'FINDINGS:\n- "Professor Jane Roe told NPR..." [https://npr.org/x]',
                "sources": [{"title": "NPR", "url": "https://npr.org/x", "excerpt": "Professor Jane Roe"}]}

    followups = [{"question": "q", "answer": "FINDINGS: ...", "source_hunter_sources": [{"url": "u"}]}]
    with patch.object(opinion, "get_llm_response", side_effect=fake_llm), \
         patch.object(opinion, "research_with_tools", side_effect=fake_research):
        piece, audit = opinion.review_loop(_PIECE, followups, "Pass the Bivens Act.", "November 15, 2026")
    assert "Professor Jane Roe told NPR" in piece and "One observer" not in piece
    assert researched and "Who told NPR" in researched[0]
    assert len(followups) == 2                                 # the lookup joins the evidence the fact check reads
    assert audit["stopped"] == "no blocking notes" and len(audit["rounds"]) == 2
    assert "the plain ending fits" in seen[1]                  # a declined note, and why, reaches the next reviewer


def test_the_review_loop_stops_at_its_backstop(monkeypatch):
    monkeypatch.setattr(opinion._config, "OPINION_REVIEW_MAX_ROUNDS", 2)
    note = json.dumps({"notes": [{"n": 1, "severity": "blocking", "quote": "Congress", "problem": "p", "suggestion": "s"}]})
    revised = "SCRIPT:\n" + _PIECE + "\nRESPONSES:\n- note 1: fixed | done"
    with patch.object(opinion, "get_llm_response",
                      side_effect=lambda p, system_prompt=None, **_: note if system_prompt == opinion.REVIEWER_PROMPT else revised):
        piece, audit = opinion.review_loop(_PIECE, [], "claim", "November 15, 2026")
    assert audit["stopped"] == "backstop: 2 rounds" and len(audit["rounds"]) == 2


def test_a_last_round_that_made_a_passage_less_accurate_is_put_back():
    """2026-11-29: rounds 1-2 kept the Roundup deal's exit rights hedged; the round-3 reviewer had the writer
    state one news summary as fact, the backstop ended the loop, and nobody reviewed that last change."""
    earlier = "The notice went out last spring.\n\nThe agreement lets him reject an award, on conditions nobody has spelled out.\n\nThat sentence is yours to write."
    final = "The notice went out in the spring.\n\nHe can reject an award only after five years unpaid.\n\nThat sentence is yours to write."
    asked = []

    def checker(prompt, system_prompt=None, **_):
        asked.append(prompt)
        return json.dumps({"restore": [{"n": 2, "why": "the agreement's own words outrank the summary"}]})
    with patch.object(opinion, "get_llm_response", side_effect=checker):
        piece, log = opinion.last_look(earlier, final, "EVIDENCE")
    assert piece.split("\n\n") == ["The notice went out in the spring.",
                                   "The agreement lets him reject an award, on conditions nobody has spelled out.",
                                   "That sentence is yours to write."]
    assert log and "outrank" in log[0]["why"]
    assert "That sentence is yours to write." not in asked[0].split("CHANGED PASSAGES:")[1]   # only changes are asked about

    # it runs only when the loop stopped on its backstop with the last revision unreviewed
    with patch.object(opinion, "review_loop", return_value=(final, {"rounds": [{"piece_after": earlier}, {"piece_after": final}],
                                                                    "stopped": "backstop: 3 rounds"})), \
         patch.object(opinion, "_check", return_value=[]), \
         patch.object(opinion, "get_llm_response", side_effect=checker):
        piece, audit = opinion.reviewed(earlier, [], "claim", "November 29, 2026")
    assert "on conditions nobody has spelled out" in piece and audit["last_look"]
    with patch.object(opinion, "review_loop", return_value=(final, {"rounds": [{"piece_after": final}], "stopped": "no blocking notes"})), \
         patch.object(opinion, "_check", return_value=[]), \
         patch.object(opinion, "get_llm_response", side_effect=AssertionError("no last look after a clean review")):
        piece, audit = opinion.reviewed(earlier, [], "claim", "November 29, 2026")
    assert piece == final


def test_the_build_is_chosen_for_the_point_and_remembered(tmp_path, monkeypatch):
    """2026-12-03: six pieces in a row used one shape (scene, concession, procedural fix for named officials,
    callback) because the briefs prescribed it. The editor now names the kind of point and the build that
    serves it, the writer gets that plan, and the history shows past builds so a repeat is a choice."""
    monkeypatch.chdir(tmp_path)
    pipeline._ensure_output_dirs()
    monkeypatch.setattr(opinion._config, "OPINION_REVIEW_ENABLED", False)
    (tmp_path / opinion._config.OPINION_HISTORY_PATH).write_text(json.dumps(
        [{"key": "2026_11_29", "topic": "Roundup settlement", "claim": "Ask at diagnosis.", "title": "t"},
         {"key": "2026_12_06", "topic": "Tea", "claim": "c", "title": "t", "kind": "a defence", "build": "a set of rules"}]))
    seen = {}

    def llm(prompt, system_prompt=None, mode=None, **kw):
        if system_prompt == opinion.PITCH_PROMPT:
            seen["pitch"] = prompt
            return json.dumps({"candidates": [{"topic": "Antibiotics", "claim": "Pay for readiness.", "why_new": "x",
                                               "style": "off the news cycle", "kind": "a hard trade-off",
                                               "build": "the other case at full strength, then one turn"}],
                               "chosen": 0, "questions": ["How many US deaths from resistant infections?"]})
        if system_prompt == opinion.WRITER_PROMPT:
            seen["writer"] = prompt
        return _fake_llm(prompt, system_prompt=system_prompt, mode=mode, **kw)
    with patch.object(opinion, "get_llm_response", side_effect=llm), \
         patch.object(review, "get_llm_response", side_effect=_fake_llm), \
         patch.object(opinion, "research_with_tools", side_effect=_fake_research), \
         patch.object(opinion, "faithfulness_flags", return_value=[]):
        opinion.write_opinion("2026_12_13", "December 13, 2026")
    assert "KIND OF POINT: a hard trade-off" in seen["writer"]
    assert "PLANNED BUILD: the other case at full strength, then one turn" in seen["writer"]
    assert "build: a set of rules" in seen["pitch"]                       # past builds are shown to the editor
    assert "procedural fix" in seen["pitch"].split("Roundup settlement")[1].split("\n")[0]   # older pieces: the old template
    last = json.loads((tmp_path / opinion._config.OPINION_HISTORY_PATH).read_text())[-1]
    assert last["build"] == "the other case at full strength, then one turn" and last["kind"] == "a hard trade-off"
    for prompt_text in (opinion.PITCH_PROMPT, opinion.WRITER_PROMPT):
        assert "who should do what" not in prompt_text and "whom you think should do what" not in prompt_text


def test_a_revision_that_runs_long_gets_one_more_try(monkeypatch):
    # 2026-12-03 sample run: the reviser answered seven blocking notes with 2,763 words for a 2,292-word
    # piece; the length check rejected it, the loop ended, and the piece kept all seven problems.
    monkeypatch.setattr(opinion._config, "OPINION_REVIEW_MAX_ROUNDS", 1)
    note = json.dumps({"notes": [{"n": 1, "severity": "blocking", "quote": "Congress", "problem": "p", "suggestion": "s"}]})
    fixed = _PIECE.replace("Congress", "The Senate", 1)
    replies = iter(["SCRIPT:\n" + _PIECE + "\n\n" + _PIECE + "\nRESPONSES:\n- note 1: fixed | done",
                    "SCRIPT:\n" + fixed + "\nRESPONSES:\n- note 1: fixed | done, shorter"])
    asked = []

    def llm(p, system_prompt=None, **_):
        if system_prompt == opinion.REVIEWER_PROMPT:
            return note
        asked.append(p)
        return next(replies)
    with patch.object(opinion, "get_llm_response", side_effect=llm):
        piece, audit = opinion.review_loop(_PIECE, [], "claim", "November 15, 2026")
    assert piece == "\n\n".join(opinion._paragraphs(fixed)) and audit["stopped"] == "backstop: 1 rounds"
    assert len(asked) == 2 and "words" in asked[1].split("EARLIER ROUNDS:")[1]


def test_the_pitch_sees_what_each_story_was_about_on_every_day(tmp_path, monkeypatch):
    """2026-12-05: "Good morning." used up one of the two sentences the pitch saw of a main story, and a
    roundup item was cut at "U.S.", so the week's big news reached the pitch as fragments."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output_scripts").mkdir()
    (tmp_path / "output_scripts" / "2026_12_03_segment_1.txt").write_text(
        "Grace: Good morning. For generations, America's population has only moved up. "
        "A new analysis says this could be the year that changes.\nEthan: Thanks, Grace.\n", encoding="utf-8")
    (tmp_path / "output_scripts" / "2026_12_04_overview.txt").write_text(
        "Government records show U.S. immigration agents held more than eight hundred pregnant women last year.\n",
        encoding="utf-8")
    digest = opinion._week_digest(date(2026, 12, 6))
    assert "## 2026_12_03" in digest and "## 2026_12_04" in digest
    assert "this could be the year that changes" in digest
    assert "held more than eight hundred pregnant women" in digest


def test_an_opinion_sunday_records_what_the_roundup_told_listeners(tmp_path, monkeypatch):
    """2026-12-07: Sunday's roundup item on the OpenAI-Anthropic cryptography statement was never recorded as
    heard (no Sunday since Nov 15 recorded any), so Monday's show told it again as news."""
    monkeypatch.chdir(tmp_path)
    pipeline._ensure_output_dirs()
    tf = SimpleNamespace(opinion=True)
    with patch.object(opinion, "write_opinion", return_value={"title": "T", "teaser": "t"}), \
         patch.object(pipeline, "index_day", return_value=0), \
         patch.object(pipeline, "get_daily_temp", return_value="sunny"), \
         patch.object(pipeline, "opinion_intro", return_value=("i1", "i2")), \
         patch.object(pipeline, "_extract_audience_learned") as extract:
        pipeline.write_opinion_scripts("December 6, 2026", "2026_12_06", "December 6", tf_result=tf)
    extract.assert_called_once_with("2026_12_06", tf)
