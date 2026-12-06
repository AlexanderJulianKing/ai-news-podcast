"""Sunday opinion section (2026-10-23): one opinion piece replaces the two main stories.

Alex's specs: it takes a side, can be about anything, runs between one and two main stories
long, is read by its own voice, and must not sound AI-written. A once-in-years story keeps
the normal show (breaking_override); otherwise the main picks join the roundup.

Stages, each saved to segment_summaries/<key>_opinion_state.json so a retry doesn't repay:
  1. pitch: Opus proposes three pieces against the week's coverage and picks one, with questions;
  2. research: the tool-using researcher answers them (quotes checked on the page);
  3. gaps: Opus revises the claim to fit the evidence and asks follow-ups, which are researched;
  4. draft: Opus writes the piece from that evidence alone; banned AI-isms are rewritten;
  5. self-check: the faithfulness pass reads the piece against those quotes, and Opus edits the whole piece
     with every flag in view (extra-high effort); new sentences are checked once more.
  6. review loop: a fresh Opus reviewer reads the finished piece; the writer answers its notes, looking
     facts up when it needs to, until a reviewer finds nothing blocking (a backstop ends runaways).
     New sentences then get the faithfulness check once.
The evidence is saved as slot 0's research record, so the usual fact check and editor run on it.
"""
import glob
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from newscaster import config as _config
from newscaster import edition
from newscaster.llm import get_llm_response
from newscaster.logging import print_and_write
from newscaster.prompts import (OPINION_EDITOR_PROMPT as EDITOR_PROMPT, OPINION_GAPS_PROMPT as GAPS_PROMPT,
                                OPINION_LAST_LOOK_PROMPT as LAST_LOOK_PROMPT,
                                OPINION_OVERRIDE_PROMPT as OVERRIDE_PROMPT,
                                OPINION_PITCH_PROMPT as PITCH_PROMPT, OPINION_REVISE_PROMPT as REVISE_PROMPT,
                                OPINION_REVIEWER_PROMPT as REVIEWER_PROMPT, OPINION_REVISER_PROMPT as REVISER_PROMPT,
                                OPINION_SOURCING_PROMPT as SOURCING_PROMPT, OPINION_WRITER_PROMPT as WRITER_PROMPT)
from newscaster.rag.indexer import build_research_record
from newscaster.research_tools import research_with_tools
from newscaster.review import faithfulness_flags, rule_on_flags
from newscaster.text_utils import extract_producer_notes

SLOT = 0
# A sentence ends at . ! or ?, but not after "U.S." or a title like "Dr." (on Dec 5 "Government records show U.S." was all the pitch saw of one story).
_SENT = re.compile(r"(?<!\b[A-Z]\.[A-Z]\.)(?<!\b(?:Mr|Ms|Dr|Jr|St)\.)(?<=[.!?])\s+")
_GREETING = re.compile(r"^(good (morning|evening|afternoon)|hello|welcome)\b", re.I)

# Phrases from the 2026-10-22 samples that real opinion writers never use (opinion/BRIEF_v2.md).
_BANNED = [
    r"\bone writer's (?:argument|view|opinion)\b", r"\bnot (?:the news desk|reporting from)\b",
    r"\bthis is (?:the|an|my) opinion\b",
    r"\bhere(?: is|'s) (?:my|the) (?:argument|logic|point|case|thing|answer)\b",
    r"\bhere(?: is|'s) where I land\b", r"\blet me (?:start|begin|be clear|walk you)\b", r"\blet's (?:start|begin)\b",
    r"\bstrongest (?:objection|counterargument|argument against)\b", r"\bdeserves? a (?:real |serious )?answer\b",
    r"\bworth taking seriously\b", r"\bchange my mind\b",
    r"\b(?:to be fair|I'll be honest|to be honest|I want to be fair)\b",
    r"\bmy argument is simple\b", r"\bthat line is the whole problem\b", r"\bthink about what that means\b",
    r"\bmake no mistake\b", r"\bit's worth noting\b", r"\bin conclusion\b",
    r"\byou (?:might|may) (?:wonder|fairly ask|be thinking|ask)\b", r"\bsome will say\b",
    r"\bend ?quote\b",
]


def is_opinion_day(day=None, which=None):
    """Sunday mornings, while the section is switched on."""
    day = day or date.today()
    return (bool(getattr(_config, "OPINION_SUNDAY_ENABLED", False)) and day.weekday() == 6
            and not edition.is_evening(which))


def breaking_override(top_headline, brief, top_headlines):
    """True when today's top story is too big to skip as the lead. On any failure, True:
    missing an opinion piece is cheaper than not leading with a war."""
    prompt = (f"TODAY'S TOP STORY: {top_headline}\n\nRESEARCH BRIEF:\n{(brief or '')[:6000]}\n\n"
              "THE DAY'S OTHER TOP HEADLINES:\n" + "\n".join(f"- {h}" for h in top_headlines[:10]))
    try:
        reply = get_llm_response(prompt, system_prompt=OVERRIDE_PROMPT, mode="routine")
    except Exception as exc:
        print_and_write(f"OPINION: override check failed ({exc!r:.200}); keeping the normal show")
        return True
    m = re.search(r"OVERRIDE:\s*(YES|NO)", reply or "", re.I)
    if not m:
        print_and_write(f"OPINION: override reply unreadable ({(reply or '')[:200]!r}); keeping the normal show")
        return True
    print_and_write(f"OPINION: override check: {(reply or '').strip()[:300]}")
    return m.group(1).upper() == "YES"


def roundup_with_mains(main_headlines, candidates):
    """On an opinion Sunday the day's two main picks lead the roundup instead."""
    return [h for h in main_headlines if h] + [c for c in candidates if c not in main_headlines]


def banned_phrases(text):
    found = []
    for pattern in _BANNED:
        found += [m.group(0) for m in re.finditer(pattern, text or "", re.I)]
    return found


def _json(reply):
    m = re.search(r"\{.*\}", reply or "", re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {(reply or '')[:200]!r}")
    return json.loads(m.group(0))


def _week_digest(today, days=7, max_chars=24000):
    """What the show aired over the last week: each main story's opening and each roundup item's first sentence."""
    lines = []
    for back in range(days, 0, -1):
        day = (today - timedelta(days=back)).strftime("%Y_%m_%d")
        for key in (day, day + edition.EVENING_SUFFIX):
            items = []
            for path in sorted(glob.glob(f"output_scripts/{key}_segment_*.txt")):
                if not edition.belongs_to(path, key):
                    continue
                # The anchor's opening plus the reporter's first answer, without greetings: "Good morning." used to
                # take one of the two sentences, so the Dec 3 population story read only "has only moved ... up".
                spoken = [ln.split(":", 1)[-1].strip() for ln in open(path, encoding="utf-8").read().split("\n") if ln.strip()]
                sents = [x for x in _SENT.split(" ".join(spoken[:2])) if x and not _GREETING.match(x)]
                items.append("MAIN: " + " ".join(sents[:4]))
            path = f"output_scripts/{key}_overview.txt"
            if os.path.exists(path):
                for para in open(path, encoding="utf-8").read().split("\n"):
                    if len(para) > 80:
                        items.append("ROUNDUP: " + _SENT.split(para.strip())[0])
            if items:
                lines.append(f"## {key}\n" + "\n".join(items))
    return "\n\n".join(lines)[-max_chars:]


def _history():
    try:
        with open(_config.OPINION_HISTORY_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return []


# What every piece before 2026-12-13 used, because the briefs prescribed it; shown to the editor as their build.
_OLD_BUILD = "scene, the usual story, concession, a procedural fix for named officials, callback to the opening"


def _plan(chosen):
    """The editor's plan for the writer: the kind of point and the build chosen to serve it."""
    if not (chosen.get("kind") or chosen.get("build")):
        return ""
    return f"KIND OF POINT: {chosen.get('kind') or 'not given'}\nPLANNED BUILD: {chosen.get('build') or 'not given'}\n"


def _research(questions, formatted_date):
    def one(question):
        try:
            r = research_with_tools(question, formatted_date)
        except Exception as exc:
            print_and_write(f"OPINION research failed for {question[:80]!r}: {exc!r:.200}")
            return {"asker": "Opinion research", "question": question, "answer": "Research failed.",
                    "source_hunter_sources": []}
        return {"asker": "Opinion research", "question": question, "answer": r.get("answer", ""),
                "source_hunter_sources": r.get("sources") or []}
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one, [q for q in questions if str(q).strip()]))


def _evidence(followups):
    return "\n\n".join(f"Q: {f['question']}\n{f['answer']}" for f in followups if f.get("source_hunter_sources"))


def _parse_piece(reply):
    reply = extract_producer_notes(reply, where="opinion piece")
    m = re.search(r"TITLE:\s*(.+?)\s*\n\s*TEASER:\s*(.+?)\s*\n\s*SCRIPT:\s*\n(.*)", reply or "", re.S)
    if not m:
        raise ValueError(f"writer reply not in TITLE/TEASER/SCRIPT form: {(reply or '')[:200]!r}")
    return m.group(1).strip().strip('"'), m.group(2).strip(), m.group(3).strip()


def _paragraphs(script):
    out = []
    for para in re.split(r"\n\s*\n", script.replace("*", "")):
        para = re.sub(r"^\s*(?:Opinion|Narrator)\s*:\s*", "", " ".join(para.split()))
        if para:
            out.append(para)
    return out


def _norm(text):
    return " ".join(re.findall(r"[a-z0-9$%]+", (text or "").lower().replace("\u2019", "'")))


def _check(script, evidence):
    # The checker finds different things on each run (9 and 15 flags on one script, 2026-10-23), so
    # two runs are merged. Most flags are false alarms; the editor sorts them out.
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(lambda _: faithfulness_flags(script, evidence), range(2)))
    flags, seen = [], set()
    for flag in runs[0] + runs[1]:
        span = _norm(flag)[:80]
        if span not in seen:
            seen.add(span)
            flags.append(flag)
    return flags


def _edit_whole(script, evidence, flags, claim):
    """One extra-high-effort Opus call: the whole piece, every flag, the evidence -> (piece, change log).
    Raises ValueError on a reply that isn't a usable piece."""
    numbered = "\n".join(f"{i}. {f}" for i, f in enumerate(flags, 1))
    reply = get_llm_response(f"THE WRITER'S BRIEF:\n{WRITER_PROMPT}\n\nCLAIM: {claim}\n\nDRAFT:\n{script}\n\n"
                             f"EVIDENCE:\n{evidence}\n\nFLAGS:\n{numbered}",
                             system_prompt=EDITOR_PROMPT, mode="opinion_editor")
    m = re.search(r"SCRIPT:\s*\n(.*?)(?:\n\s*CHANGES:\s*\n(.*))?\s*$", reply or "", re.S)
    if not m:
        raise ValueError(f"editor reply has no SCRIPT: {(reply or '')[:200]!r}")
    piece = extract_producer_notes(m.group(1), where="opinion editor").strip()
    before, after = len(script.split()), len(piece.split())
    if not 0.85 * before <= after <= 1.15 * before:
        raise ValueError(f"editor returned {after} words for a {before}-word draft")
    return piece, (m.group(2) or "").strip()


def _on_new_text(flags, old):
    """Flags whose quoted wording isn't in the old script: they point at sentences the editor wrote."""
    old_norm, out = _norm(old), []
    for flag in flags:
        spans = re.findall(r"[“\"](.+?)[”\"]", flag)
        # split the checker's quotes at ellipses and its own "[with]" insertions
        parts = [_norm(p) for s in spans for p in re.split(r"\.\.\.|…|/|\[[^\]]*\]", s) if len(_norm(p)) > 12]
        if parts and any(p not in old_norm for p in parts):
            out.append(flag)
    return out


def self_check(script, evidence, claim=""):
    """Check the piece against the writer's own evidence and have Opus edit it whole. Returns (script, audit).

    The faithfulness pass flags it; one Opus call at extra-high effort judges every flag and returns the
    piece (OPINION_EDITOR_PROMPT). The pass then rereads only the sentences the editor wrote, and any flag
    there gets one more round. If the editor fails, the sentence-by-sentence ruling runs instead.
    """
    flags = _check(script, evidence)
    if not flags or not _config.OPINION_EDITOR_ENABLED:
        new, audit = rule_on_flags(script, evidence, flags, SOURCING_PROMPT, label="opinion self-check")
        return new, dict(audit, editor="sentence-ruling", editor_failed=None)
    try:
        edited, changes = _edit_whole(script, evidence, flags, claim)
    except Exception as exc:
        print_and_write(f"OPINION editor failed ({exc!r:.200}); falling back to the sentence ruling")
        new, audit = rule_on_flags(script, evidence, flags, SOURCING_PROMPT, label="opinion self-check")
        return new, dict(audit, editor="sentence-ruling", editor_failed=repr(exc)[:300])
    audit = {"editor": "whole-piece", "editor_failed": None, "flags": flags, "changes": changes,
             "new_text_flags": [], "second_round": None}
    print_and_write(f"OPINION editor: {len(flags)} flag(s) judged, {len(script.split())} -> {len(edited.split())} words")
    late = _on_new_text(_check(edited, evidence), script)
    if late:
        audit["new_text_flags"] = late
        print_and_write(f"OPINION editor: {len(late)} flag(s) on sentences it wrote; one more round")
        try:
            edited, audit["second_round"] = _edit_whole(edited, evidence, late, claim)
        except Exception as exc:
            print_and_write(f"OPINION editor second round failed ({exc!r:.200}); keeping the first edit")
            audit["second_round"] = f"failed: {exc!r:.300}"
    found = [p for p in banned_phrases(edited) if p not in banned_phrases(script)]
    if found:
        print_and_write(f"OPINION editor introduced banned phrases {found}")
    return edited, audit


def _review_notes(piece, evidence, declined):
    """A fresh reviewer's notes on the piece: it sees the brief, the evidence and the piece, never the claim
    or the writing history, plus notes the writer declined earlier and why."""
    prior = "\n".join(f"- on {d['quote']!r}: {d['problem']} -- the writer declined: {d['reason']}" for d in declined)
    reply = get_llm_response(f"THE WRITER'S BRIEF:\n{WRITER_PROMPT}\n\nEVIDENCE:\n{evidence}\n\nPIECE:\n{piece}\n\n"
                             f"NOTES THE WRITER DECLINED EARLIER:\n{prior or 'None.'}",
                             system_prompt=REVIEWER_PROMPT, mode="heavy")
    return [n for n in (_json(reply).get("notes") or []) if isinstance(n, dict)]


def _revise(piece, evidence, claim, notes, history, lookups_done, length_note=""):
    user = (f"THE BRIEF:\n{WRITER_PROMPT}\n\nCLAIM: {claim}\n\nEVIDENCE:\n{evidence}\n\nPIECE:\n{piece}\n\n"
            f"EDITOR'S NOTES:\n{json.dumps(notes, ensure_ascii=False, indent=1)}\n\nEARLIER ROUNDS:\n{history or 'None.'}")
    if length_note:
        user += f"\n\n{length_note}"
    if lookups_done:
        user += "\n\nWhat you asked to look up is now in the evidence (the last entries). Revise now; no more lookups."
    return get_llm_response(user, system_prompt=REVISER_PROMPT, mode="heavy")


def _lookups(reply):
    if "SCRIPT:" in (reply or "") or "LOOKUPS:" not in (reply or ""):
        return []
    block = reply.split("LOOKUPS:", 1)[1]
    return [q.strip() for q in re.findall(r"^\s*[-*\d.)]+\s*(.+)$", block, re.M) if q.strip()][:3]


def _parse_revision(reply, before):
    m = re.search(r"SCRIPT:\s*\n(.*?)\n\s*RESPONSES:\s*\n(.*)$", reply or "", re.S)
    if not m:
        raise ValueError(f"reviser reply not in SCRIPT/RESPONSES form: {(reply or '')[:200]!r}")
    piece = "\n\n".join(_paragraphs(extract_producer_notes(m.group(1), where="opinion reviser")))
    if not 0.7 * len(before.split()) <= len(piece.split()) <= 1.15 * len(before.split()):
        raise ValueError(f"reviser returned {len(piece.split())} words for a {len(before.split())}-word piece")
    return piece, m.group(2).strip()


def review_loop(script, followups, claim, formatted_date):
    """Fresh reviewer -> writer, until a reviewer finds nothing blocking. Returns (piece, audit).

    The backstop (OPINION_REVIEW_MAX_ROUNDS, OPINION_REVIEW_MAX_SECONDS) only ends runaways. Lookups the
    writer asks for are appended to followups, so the fact check and the research record see them. A
    failed call ends the loop and keeps the last good version.
    """
    max_rounds = getattr(_config, "OPINION_REVIEW_MAX_ROUNDS", 3)
    deadline = time.time() + getattr(_config, "OPINION_REVIEW_MAX_SECONDS", 1500)
    audit, declined, history = {"rounds": [], "stopped": None}, [], ""
    for n in range(1, max_rounds + 1):
        if time.time() > deadline:
            audit["stopped"] = "backstop: time"
            break
        try:
            notes = _review_notes(script, _evidence(followups), declined)
        except Exception as exc:
            audit["stopped"] = f"reviewer failed: {exc!r:.200}"
            break
        blocking = [x for x in notes if str(x.get("severity", "")).lower() == "blocking"]
        rnd = {"round": n, "notes": notes}
        audit["rounds"].append(rnd)
        print_and_write(f"OPINION review round {n}: {len(blocking)} blocking, {len(notes) - len(blocking)} optional"
                        + "".join(f" | {x.get('problem', '')[:90]}" for x in blocking))
        if not blocking:
            audit["stopped"] = "no blocking notes"
            break
        try:
            reply = _revise(script, _evidence(followups), claim, notes, history, lookups_done=False)
            questions = _lookups(reply)
            if questions:
                rnd["lookups"] = questions
                print_and_write(f"OPINION review: the writer looks up {questions}")
                followups.extend(_research(questions, formatted_date))
                reply = _revise(script, _evidence(followups), claim, notes, history, lookups_done=True)
            try:
                script, responses = _parse_revision(reply, script)
            except ValueError as exc:
                if "words for a" not in str(exc):
                    raise
                # a revision outside the length limits gets one more try before the round is lost
                words = len(script.split())
                print_and_write(f"OPINION review: {exc}; asking once more")
                reply = _revise(script, _evidence(followups), claim, notes, history, lookups_done=True,
                                length_note=(f"Your last revision ran to the wrong length ({exc}). Answer the notes again and keep "
                                             f"the piece between {int(0.7 * words)} and {int(1.15 * words)} words: cut as you fix."))
                script, responses = _parse_revision(reply, script)
        except Exception as exc:
            audit["stopped"] = f"writer failed: {exc!r:.200}"
            print_and_write(f"OPINION review: {audit['stopped']}; keeping the last version")
            break
        rnd["responses"] = responses
        rnd["piece_after"] = script        # to tell later whether the later rounds help
        by_n = {str(x.get("n")): x for x in notes}
        for num, reason in re.findall(r"note\s*(\d+):\s*declined\s*\|\s*(.+)", responses, re.I):
            x = by_n.get(num, {})
            declined.append({"quote": x.get("quote", ""), "problem": x.get("problem", ""), "reason": reason.strip()})
        history += (f"ROUND {n} NOTES:\n{json.dumps(notes, ensure_ascii=False)}\nYOUR ANSWERS:\n{responses}\n\n")
    else:
        audit["stopped"] = f"backstop: {max_rounds} rounds"
    print_and_write(f"OPINION review: stopped after {len(audit['rounds'])} round(s): {audit['stopped']}")
    return script, audit


def last_look(earlier, final, evidence):
    """Check the passages the last review round changed, and put back any it made less accurate.

    2026-11-29: two rounds kept the Roundup deal's exit rights hedged, as the agreement's text required. The
    third reviewer had the writer state one news summary as fact, the backstop ended the loop there, and
    that unreviewed change aired as the piece's central claim. Returns (piece, [what was put back]).
    """
    import difflib
    old, new = _paragraphs(earlier), _paragraphs(final)
    passages = []                                     # (new start, new end, old text, new text)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != "replace":
            continue
        if i2 - i1 == j2 - j1:
            passages += [(j1 + k, j1 + k + 1, old[i1 + k], new[j1 + k]) for k in range(j2 - j1)]
        else:
            passages.append((j1, j2, "\n\n".join(old[i1:i2]), "\n\n".join(new[j1:j2])))
    if not passages:
        return final, []
    listing = "\n\n".join(f"PASSAGE {n}\nBEFORE: {b}\nAFTER: {a}" for n, (_s, _e, b, a) in enumerate(passages, 1))
    reply = get_llm_response(f"EVIDENCE:\n{evidence}\n\nCHANGED PASSAGES:\n{listing}",
                             system_prompt=LAST_LOOK_PROMPT, mode="heavy")
    log = []
    for item in _json(reply).get("restore") or []:
        try:
            n = int(item.get("n"))
        except (AttributeError, TypeError, ValueError):
            continue
        if 1 <= n <= len(passages) and n not in [entry["n"] for entry in log]:
            log.append({"n": n, "why": str(item.get("why") or ""), "put_back": passages[n - 1][2], "removed": passages[n - 1][3]})
    for entry in sorted(log, key=lambda e: -passages[e["n"] - 1][0]):      # from the end, so indexes hold
        start, end, before, _after = passages[entry["n"] - 1]
        new[start:end] = before.split("\n\n")
        print_and_write(f"OPINION last look: put back \"{before[:120]}...\" ({entry['why'][:160]})")
    return "\n\n".join(new), log


def reviewed(script, followups, claim, formatted_date):
    """The review loop, then the faithfulness check on the sentences it changed (one editor round).
    Any failure keeps the piece as it came in."""
    before = script
    try:
        script, audit = review_loop(script, followups, claim, formatted_date)
        rounds = audit.get("rounds") or []
        if str(audit.get("stopped") or "").startswith("backstop") and rounds and rounds[-1].get("piece_after") == script:
            earlier = rounds[-2].get("piece_after") if len(rounds) > 1 else before     # the last version a reviewer read
            try:
                script, audit["last_look"] = last_look(earlier or before, script, _evidence(followups))
                audit["last_look"] = audit["last_look"] or "nothing put back"
            except Exception as exc:
                audit["last_look"] = f"failed: {exc!r:.200}"
                print_and_write(f"OPINION last look failed ({exc!r:.200}); keeping the last round's version")
        if script != before:
            evidence = _evidence(followups)
            late = _on_new_text(_check(script, evidence), before)
            audit["new_text_flags"] = late
            if late:
                print_and_write(f"OPINION review: {len(late)} flag(s) on revised sentences; one editor round")
                script, audit["new_text_edit"] = _edit_whole(script, evidence, late, claim)
        found = [p for p in banned_phrases(script) if p not in banned_phrases(before)]
        if found:
            print_and_write(f"OPINION review introduced banned phrases {found}")
        return script, audit
    except Exception as exc:
        print_and_write(f"OPINION review failed ({exc!r:.200}); airing the piece as it was")
        return before, {"failed": repr(exc)[:300]}


def write_opinion(key, formatted_date):
    """Write the opinion segment (slot 0), its research record, the episode title and the history entry."""
    state_path = f"segment_summaries/{key}_opinion_state.json"
    try:
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, json.JSONDecodeError):
        state = {}

    def save():
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    today = edition.key_date(key) or date.today()
    if "pitch" not in state:
        recent = "\n".join(f"- {h.get('key')}: {h.get('topic')} — {h.get('claim')} [build: {h.get('build') or _OLD_BUILD}]"
                           for h in _history()[-12:]) or "None yet."
        user = (f"TODAY: {formatted_date}. The piece airs this morning.\n\nTHIS WEEK'S COVERAGE ON THE SHOW:\n"
                f"{_week_digest(today) or 'Unavailable.'}\n\nRECENT OPINION PIECES (don't repeat a topic or claim; each "
                f"one's build is shown):\n{recent}")
        state["pitch"] = _json(get_llm_response(user, system_prompt=PITCH_PROMPT, mode="heavy"))
        save()
    pitch = state["pitch"]
    chosen = pitch["candidates"][int(pitch.get("chosen", 0))]
    print_and_write(f"OPINION pitch: {chosen.get('style')} | {chosen.get('topic')} | {chosen.get('claim')}")

    if "followups" not in state:
        state["followups"] = _research(pitch.get("questions", [])[:10], formatted_date)
        save()
    if "claim" not in state:
        user = (f"TOPIC: {chosen.get('topic')}\nCLAIM: {chosen.get('claim')}\n{_plan(chosen)}\nEVIDENCE:\n"
                f"{_evidence(state['followups']) or 'None found.'}")
        gaps = _json(get_llm_response(user, system_prompt=GAPS_PROMPT, mode="routine"))
        state["followups"] += _research(gaps.get("questions", [])[:6], formatted_date)
        state["claim"] = gaps.get("claim") or chosen.get("claim")
        save()
    followups = state["followups"]
    evidence = _evidence(followups)
    if not evidence:
        raise RuntimeError("opinion research found no usable evidence")

    user = (f"TODAY: {formatted_date}\nTOPIC: {chosen.get('topic')}\nCLAIM: {state['claim']}\n"
            f"WHY IT ISN'T THE USUAL TAKE: {chosen.get('why_new')}\n{_plan(chosen)}\n"
            f"EVIDENCE (direct quotes with their pages):\n{evidence}")
    title, teaser, script = _parse_piece(get_llm_response(user, system_prompt=WRITER_PROMPT, mode="heavy"))
    words = len(script.split())
    if not 1400 <= words <= 3200:
        print_and_write(f"OPINION draft is {words} words; asking for 1,700 to 2,600")
        title, teaser, script = _parse_piece(get_llm_response(
            user + f"\n\nYour last draft was {words} words. Write 1,700 to 2,600.", system_prompt=WRITER_PROMPT, mode="heavy"))
    found = banned_phrases(script)
    if found:
        print_and_write(f"OPINION draft uses banned phrases {found}; rewriting those sentences")
        revised = get_llm_response("BANNED PHRASES FOUND: " + "; ".join(found) + "\n\nSCRIPT:\n" + script,
                                   system_prompt=REVISE_PROMPT, mode="routine")
        if revised and len(revised.split()) > 0.8 * len(script.split()):
            script = revised.strip()
        left = banned_phrases(script)
        if left:
            print_and_write(f"OPINION: banned phrases remain after the rewrite: {left}")

    # Check the piece against the quotes its writer saw (the later fact check reads far more text, and
    # its editor fixes contradictions but never cuts an unsupported claim or a wrong attribution).
    script, state["self_check"] = self_check(script, evidence, claim=state["claim"])
    save()
    if getattr(_config, "OPINION_REVIEW_ENABLED", False):
        script, state["review"] = reviewed(script, followups, state["claim"], formatted_date)
        state["followups"] = followups
        save()

    paragraphs = _paragraphs(script)
    record = build_research_record(key, SLOT, chosen.get("topic", ""), None, [], followups)
    with open(f"segment_summaries/{key}_segment{SLOT}_research.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    # No teaser here: the intro already summarizes the piece, and Grace said it twice (Alex, 2026-11-09)
    handoff = ("Grace: It's Sunday, so in place of our main stories we turn to our opinion section. Today's piece was "
               "written by an AI model from sourced research, and it doesn't necessarily reflect the views "
               "of Alex or of this program.")
    with open(f"output_scripts/{key}_segment_{SLOT}.txt", "w", encoding="utf-8") as f:
        f.write(handoff + "\n" + "\n".join(f"Opinion: {p}" for p in paragraphs) + "\n")
    title = re.sub(r"\s*,\s*", " — ", title)       # the uploader splits this file on commas
    with open(f"episode_titles/{key}.txt", "w", encoding="utf-8") as f:
        f.write(f"Opinion: {title}")
    history = _history() + [{"key": key, "topic": chosen.get("topic"), "claim": state["claim"], "title": title,
                             "kind": chosen.get("kind"), "build": chosen.get("build")}]
    with open(_config.OPINION_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print_and_write(f"OPINION written: {title!r}, {sum(len(p.split()) for p in paragraphs)} words, "
                    f"{len(paragraphs)} paragraphs, {sum(bool(f.get('source_hunter_sources')) for f in followups)} "
                    f"of {len(followups)} lookups with evidence")
    return {"title": title, "teaser": teaser}
