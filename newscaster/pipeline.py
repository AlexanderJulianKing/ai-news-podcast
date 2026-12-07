import json
import newscaster.config as _config
from concurrent.futures import ThreadPoolExecutor
import os
import time
from datetime import date

from newscaster import edition
from newscaster.logging import print_and_write
from newscaster.dates import format_spoken_date
from newscaster.text_utils import find_quoted_strings
from newscaster.prompts import (
    FOLLOW_UP_PROMPT_TEMPLATE,
    CHALLENGING_FOLLOW_UP_PROMPT_TEMPLATE,
    AUDIENCE_LEARNED_EXTRACTION_PROMPT,
    OVERVIEW_AUDIENCE_LEARNED_PROMPT,
    outro_for,
    RAG_REFINE_PROMPT,
)
from newscaster.llm import get_llm_response, call_with_default, LLMError
from newscaster.scrapers.topic_finder import topic_finder, TopicFinderResult, brief_is_unverified
from newscaster.search import search_web
from newscaster.scrapers.topic_finder import result_piper
from newscaster.dedup import update_audience_learned, save_ledger
from newscaster.weather import get_daily_temp
from newscaster.script.headlines import story_gatherer, headline_maker
from newscaster.script.intro import intro_writer, opinion_intro
from newscaster.script.segments import segments_writer
from newscaster.rag.indexer import index_day, build_research_record
from newscaster.rag.retrieve import retrieve_prior_research
from newscaster.research_agent import run_adaptive_research
from newscaster.source_hunter import answer_with_escalation
# Audio modules are lazy-imported in generate_audio() to avoid pulling
# google.cloud.texttospeech / pydub at module load time (those imports break
# in some test environments and aren't needed for the gather/script stages).


def _run_follow_up_rounds(summary_prompt, follow_up_prompt_text, challenging_follow_up_prompt_text,
                          followups=None, topic=None, formatted_date=None):
    """Run multiple follow-up question rounds to enrich a story summary.

    Each round: generate a follow-up question, answer it through the controlled
    source-hunter apparatus, and append both to the summary. Runs through light,
    standard, plus, and heavy question-generation modes.
    """
    rounds = [
        (follow_up_prompt_text, 'light', 'Gemini Flash Lite'),
        (challenging_follow_up_prompt_text, 'light', 'Gemini Flash Lite'),
        (follow_up_prompt_text, 'standard', 'GPT-6 Luna'),
        (challenging_follow_up_prompt_text, 'standard', 'GPT-6 Luna'),
        (follow_up_prompt_text, 'plus', 'Gemini Pro 3.1'),
        (challenging_follow_up_prompt_text, 'plus', 'Gemini Pro 3.1'),
        (follow_up_prompt_text, 'heavy', 'Claude Opus 5.5'),
        (challenging_follow_up_prompt_text, 'heavy', 'Claude Opus 5.5'),
    ]

    for prompt_template, mode, asker_name in rounds:
        try:
            follow_up_creator_response = get_llm_response(summary_prompt, system_prompt=prompt_template, mode=mode)
        except LLMError as e:
            print_and_write(f'follow-up question creation failed ({asker_name}): {e}; skipping this round')
            continue

        if mode == 'heavy':
            print_and_write('heavy follow_up_creator_response', follow_up_creator_response)

        if "\"" in follow_up_creator_response or "\'" in follow_up_creator_response:
            follow_up_question = find_quoted_strings(follow_up_creator_response)[0]
        else:
            follow_up_question = follow_up_creator_response

        is_challenging = (prompt_template == challenging_follow_up_prompt_text)
        label = 'challenging follow_up_question' if is_challenging else 'follow_up_question'
        print_and_write(label, follow_up_question)
        try:
            response = _answer_research_question(follow_up_question, topic, formatted_date)
        except LLMError as e:
            print_and_write(f'follow-up source-hunter answer failed ({asker_name}): {e}; skipping this round')
            continue
        print_and_write(response)

        summary_prompt = summary_prompt + '\n' + f'{asker_name} asked:' + follow_up_question + '\nControlled source hunter reported:\n' + response
        if followups is not None:
            followups.append({
                "asker": asker_name,
                "question": follow_up_question,
                "answer": response,
                "challenging": is_challenging,
            })

    return summary_prompt


def _answer_research_question(question, topic=None, formatted_date=None):
    """Answer a research question with source-hunter standard, then advanced."""
    import newscaster.config as _config
    if not _config.SOURCE_HUNTER_ENABLED:
        raise LLMError("source hunter is disabled for research question answering")

    result = answer_with_escalation(question, topic=topic, formatted_date=formatted_date)
    if result.status == "success":
        return result.answer
    raise LLMError(
        f"source hunter could not answer research question (status={result.status})"
    )


def _manifest_path(formatted_date2):
    return "segment_summaries/{}_GATHER_MANIFEST.json".format(formatted_date2)


class _ManifestCorruptError(Exception):
    """Raised when a manifest is unreadable but slot summaries already exist on disk —
    in that case silently treating the manifest as absent would re-run topic_finder
    and pair newly-picked topics with stale slot summaries. Better to fail loudly."""


def _atomic_write_text(path, content):
    """Write text to `path` atomically: write to a sibling tmp file, fsync, then
    os.replace. A crash mid-write leaves either the old file or no file —
    never a half-written truncated artifact."""
    tmp_path = path + ".tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _save_manifest(tf_result, formatted_date2):
    """Persist tf_result to disk atomically so partial reruns can reuse the
    original topic selection without risking a half-written file."""
    if not isinstance(tf_result, TopicFinderResult):
        return
    from dataclasses import asdict
    payload = json.dumps(asdict(tf_result), ensure_ascii=False, indent=2)
    _atomic_write_text(_manifest_path(formatted_date2), payload)


def _existing_slot_summary_paths(formatted_date2):
    import glob as _glob
    return _glob.glob("segment_summaries/{}_segment*_summary.txt".format(formatted_date2))


def _load_manifest(formatted_date2):
    """Load and reconstitute a TopicFinderResult from disk.

    Returns None if the manifest is genuinely absent AND no slot summaries exist
    (a truly fresh state). Raises _ManifestCorruptError if any of these hold while
    slot summaries DO exist on disk — silently treating those cases as absent
    would re-run topic_finder and orphan stale summaries against new picks:
      - manifest file missing
      - manifest unreadable (JSON decode error, IO error)
      - manifest schema doesn't match TopicFinderResult fields
      - manifest top-level isn't a dict (e.g. naked list)
    """
    path = _manifest_path(formatted_date2)
    has_slot_summaries = bool(_existing_slot_summary_paths(formatted_date2))

    if not os.path.exists(path):
        if has_slot_summaries:
            raise _ManifestCorruptError(
                f"Manifest at {path} is missing but slot summaries already exist — "
                f"refusing to silently re-pick topics. Delete the slot summaries (and any matching _research.json sidecars) to force a clean rerun."
            )
        return None

    try:
        with open(path, 'r', encoding='utf-8') as f:
            payload = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        if has_slot_summaries:
            raise _ManifestCorruptError(
                f"Manifest at {path} is corrupt ({e}) but slot summaries already exist — "
                f"refusing to silently re-pick topics. Delete the slot summaries (and any matching _research.json sidecars) to force a clean rerun, "
                f"or repair the manifest."
            ) from e
        print_and_write(f"Failed to load gather manifest at {path}: {e}; treating as absent (no slot summaries to orphan)")
        return None

    if not isinstance(payload, dict):
        msg = f"Manifest at {path} has wrong top-level type ({type(payload).__name__}); expected dict"
        if has_slot_summaries:
            raise _ManifestCorruptError(msg + " — refusing to silently re-pick topics. Delete slot summaries (and any matching _research.json sidecars) to force a clean rerun.")
        print_and_write(msg + "; treating as absent (no slot summaries to orphan)")
        return None

    # Side story briefs were tuples; JSON round-trips them as lists.
    briefs = payload.get('side_story_briefs') or []
    payload['side_story_briefs'] = [tuple(b) if isinstance(b, list) and len(b) == 2 else b for b in briefs]
    try:
        return TopicFinderResult(**payload)
    except TypeError as e:
        if has_slot_summaries:
            raise _ManifestCorruptError(
                f"Manifest schema mismatch at {path} ({e}) but slot summaries already exist — "
                f"refusing to silently re-pick topics. Delete the slot summaries (and any matching _research.json sidecars) to force a clean rerun."
            ) from e
        print_and_write(f"Manifest schema mismatch at {path}: {e}; treating as absent (no slot summaries to orphan)")
        return None


def gather_news(formatted_date, formatted_date2):
    """Stage 1: Scrape news, search for details, and write segment summaries.

    Idempotent across reruns:
    - GATHER_COMPLETE marker present → skip; load and return the manifest so
      downstream stages still see arc_context / ledger / side_story_briefs.
    - Marker absent but manifest present → reuse the original topic selection
      (don't re-run topic_finder, which is expensive AND non-deterministic, so
      a re-pick could orphan existing slot summaries).
    - Marker absent and manifest absent → fresh run.
    Within the topic loop, slots whose summary file already exists are reused
    rather than re-gathered.
    """
    marker_path = "segment_summaries/{}_GATHER_COMPLETE.flag".format(formatted_date2)

    if os.path.exists(marker_path):
        print_and_write(f"Gather already complete for {formatted_date2} (marker exists); loading manifest")
        manifest = _load_manifest(formatted_date2)
        if manifest is None:
            print_and_write(f"WARNING: marker present but manifest missing/corrupt; downstream arc_context unavailable")
        # Self-heal: a prior run may have written research sidecars but failed to index
        # them (e.g. a transient embedding-API error) before the marker was written.
        # index_day is idempotent and skips already-indexed chunks, so retrying here is
        # cheap and recovers the corpus on the next (same-day) run.
        try:
            index_day(formatted_date2)
        except Exception as e:
            print_and_write(f"RAG index_day (marker-present retry) failed for {formatted_date2}: {e}; continuing")
        return manifest

    # Try to reuse a previous run's topic selection before re-paying for topic_finder.
    tf_result = _load_manifest(formatted_date2)
    if tf_result is not None:
        print_and_write(f"Reusing topic selection from manifest at {_manifest_path(formatted_date2)}")
    else:
        tf_result = topic_finder(formatted_date)

    # Support both TopicFinderResult and legacy tuple
    if isinstance(tf_result, TopicFinderResult):
        topics = tf_result.topics
        overview = tf_result.overview
        follow_up_prompt_text = tf_result.follow_up_prompt_text
        challenging_follow_up_prompt_text = tf_result.challenging_follow_up_prompt_text
        topic_links = list(getattr(tf_result, "topic_links", None) or [])
    else:
        topics, overview, follow_up_prompt_text, challenging_follow_up_prompt_text = tf_result
        tf_result = None
        topic_links = []

    # Persist the manifest as soon as topics are pinned, so a crash mid-loop still
    # leaves a recoverable state for the next run.
    _save_manifest(tf_result, formatted_date2)

    stories: dict[int, str] = {}
    slot_records: dict[int, tuple] = {}  # slot -> (articles, followups)

    arc_context = getattr(tf_result, "arc_context", None) or []

    to_gather = []
    for topic_index, topic in enumerate(topics):
        topic_OG = topic
        existing_summary = "segment_summaries/{}_segment{}_summary.txt".format(formatted_date2, topic_index)
        if os.path.exists(existing_summary):
            with open(existing_summary, 'r', encoding='utf-8') as f:
                existing_text = f.read()
            if existing_text.strip():
                stories[topic_index] = existing_text
                print_and_write(f"Slot {topic_index} already has a summary on disk; reusing (skipping gather)")
                continue
            # Empty/whitespace summary file — treat as absent and re-gather.
            print_and_write(f"Slot {topic_index} summary on disk is empty/whitespace; will re-gather")
        to_gather.append((topic_index, topic))

    # The main stories are independent, so they are researched side by side; each
    # story's own research rounds still run in order inside _gather_one_topic.
    def _gather_slot(item):
        topic_index, topic = item
        articles, followups = [], []
        try:
            summary = _gather_one_topic(
                topic, topic_index, formatted_date, formatted_date2,
                follow_up_prompt_text, challenging_follow_up_prompt_text,
                articles=articles, followups=followups,
                links=topic_links[topic_index] if topic_index < len(topic_links) else None,
            )
        except LLMError as e:
            print_and_write(
                f'GATHER FAILURE: topic "{topic}" (slot {topic_index}) failed: {e}; '
                f'slot will be empty and skipped downstream'
            )
            return topic_index, None, None
        return topic_index, summary, (articles, followups)

    workers = max(1, len(to_gather)) if getattr(_config, 'PARALLEL_STORY_RESEARCH', True) else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for topic_index, summary, record in pool.map(_gather_slot, to_gather):
            if summary is None:
                continue
            stories[topic_index] = summary
            slot_records[topic_index] = record

    for i, summary_text in stories.items():
        _atomic_write_text(
            "segment_summaries/{}_segment{}_summary.txt".format(formatted_date2, i),
            summary_text,
        )

    # Write per-slot research sidecars (provenance + Q&A) for freshly-gathered slots.
    for slot, (articles, followups) in slot_records.items():
        arc = arc_context[slot] if slot < len(arc_context) else None
        arc_slug = arc.get("slug") if isinstance(arc, dict) else None
        topic_str = topics[slot] if slot < len(topics) else ""
        record = build_research_record(
            formatted_date2, slot, topic_str, arc_slug, articles, followups
        )
        _atomic_write_text(
            "segment_summaries/{}_segment{}_research.json".format(formatted_date2, slot),
            json.dumps(record, ensure_ascii=False, indent=2),
        )

    # Index the day's research (non-critical: never let it break gather).
    try:
        indexed = index_day(formatted_date2)
        print_and_write(f"Indexed {indexed} research chunks for {formatted_date2}")
    except Exception as e:
        print_and_write(f"RAG index_day failed for {formatted_date2}: {e}; continuing")

    _atomic_write_text(
        "output_scripts/{}_overview.txt".format(formatted_date2),
        overview,
    )

    # Only mark gather complete if at least one slot was actually gathered.
    # Otherwise an all-failed transient becomes sticky: the next run sees the
    # marker, returns the manifest, and write_scripts then loops forever
    # against zero summaries (it can't write SCRIPTS_COMPLETE either).
    if stories or getattr(tf_result, "opinion", False):   # an opinion Sunday has no main stories by design
        _atomic_write_text(marker_path, formatted_date2)
    else:
        print_and_write(
            f"GATHER WARNING: zero topics produced summaries for {formatted_date2}; "
            f"NOT writing GATHER_COMPLETE marker so the next run will retry"
        )

    return tf_result


def _degenerate_reason(text):
    """Detect a collapsed LLM response (repetition loop, empty, or stub).

    Returns a reason string when the text is unusable, else None. On 2026-08-24 the
    standard model emitted the word "our" for 16,384 tokens here; that became a
    story summary, and the meta-reply the script writer produced from it aired.
    Thresholds are tuned for SUPER summaries (medians ~4,000-5,000 chars), not for
    the much shorter per-article summaries.
    """
    import collections

    if not text or not text.strip():
        return "empty response"
    words = text.split()
    if len(words) < 80:
        return "too short ({} words)".format(len(words))
    uniq_ratio = len(set(w.lower() for w in words)) / len(words)
    if uniq_ratio < 0.15:
        return "unique-word ratio {:.3f} below 0.15".format(uniq_ratio)
    longest = run = 1
    prev = None
    for w in words:
        if w == prev:
            run += 1
            longest = max(longest, run)
        else:
            run, prev = 1, w
    if longest > 25:
        return "same word repeated {}x consecutively".format(longest)
    top, count = collections.Counter(w.lower() for w in words).most_common(1)[0]
    if count / len(words) > 0.25:
        return "word '{}' is {:.0%} of the output".format(top, count / len(words))
    return None


def _super_summary_with_retry(summary_prompt, summary_prompt_alpha, topic_index):
    """Run the super-summary call, escalating models if the output collapses."""
    last_reason = None
    for mode in ("standard", "advanced", "heavy"):
        candidate = get_llm_response(
            summary_prompt, system_prompt=summary_prompt_alpha, mode=mode
        )
        reason = _degenerate_reason(candidate)
        if reason is None:
            if mode != "standard":
                print_and_write(
                    "SUPER SUMMARY [slot={}]: recovered on mode={}".format(topic_index, mode)
                )
            return candidate
        last_reason = reason
        print_and_write(
            "SUPER SUMMARY DEGENERATE [slot={}, mode={}]: {}; retrying on next model".format(
                topic_index, mode, reason
            )
        )
    raise LLMError(
        "super summary collapsed on every model for slot {} (last: {})".format(
            topic_index, last_reason
        )
    )


def _augment_with_prior_research(super_summary, formatted_date2):
    """Fold dated prior coverage into the draft summary. Gated + fail-safe:
    returns the un-augmented draft when disabled, on no hits, or on any error."""
    import newscaster.config as _config
    if not _config.RAG_AUGMENT_ENABLED:
        return super_summary
    try:
        hits = retrieve_prior_research(super_summary, exclude_date=formatted_date2)
        if not hits:
            return super_summary
        context = "\n\n".join(
            f"[Prior coverage — {h.outlet or 'unknown'}, {h.date}]\n{h.text}" for h in hits
        )
        user_prompt = (
            f"TODAY'S SYNTHESIS:\n{super_summary}\n\n"
            f"BACKGROUND FROM PRIOR COVERAGE:\n{context}"
        )
        enriched = get_llm_response(user_prompt, system_prompt=RAG_REFINE_PROMPT, mode="standard")
        print_and_write(f"RAG: augmented summary with {len(hits)} prior-coverage chunks")
        return enriched
    except Exception as e:
        print_and_write(f"RAG augment failed: {e}; using un-augmented summary")
        return super_summary


# Sites whose pages can't be read without logging in. On 2026-10-12 the DOJ Civil Rights
# story's article search came back mostly Instagram posts; they passed the relevance check,
# every scrape failed, and a main story was dropped from the show.
_UNREADABLE_DOMAINS = ("instagram.com", "facebook.com", "tiktok.com", "x.com", "twitter.com",
                       "reddit.com", "threads.net", "linkedin.com", "youtube.com")


def _unreadable(url):
    host = (url or "").split("//", 1)[-1].split("/", 1)[0].lower()
    return any(host == d or host.endswith("." + d) for d in _UNREADABLE_DOMAINS)


def _article_search(query, num_results, days_prior=1):
    """search_web for news articles, without login-walled social sites."""
    excluded = " ".join(f"-site:{d}" for d in _UNREADABLE_DOMAINS)
    results = search_web(f"{query} {excluded}", num_results, days_prior=days_prior)
    return [r for r in results if not _unreadable(r.get("url"))]


def _search_with_waits(query, num_results, days_prior=1):
    """_article_search, retried with growing waits when the search itself errors."""
    for waiting_duration in [0, 5, 60, 60, 300, 600]:
        time.sleep(waiting_duration)
        try:
            return _article_search(query, num_results, days_prior=days_prior)
        except Exception as e:
            print_and_write(f'Article search failed: {e}')
    return []


def _collect_articles(topic, topic_index, formatted_date, formatted_date2, articles=None, links=None):
    """Read up to 3 articles about a main story. Returns (summary_prompt, article_count).

    The story's Tier-2 brief links come first (2026-10-12): the brief has already found
    real coverage, while a fresh search can miss it (that morning the DOJ Civil Rights
    story's search returned unreadable Instagram posts and the story was dropped, though
    its brief had cited NPR, WYPR, justice.gov and Bloomberg Law). Then the searches run as
    before: today, the last 3 days, then a rephrased query. Raises when nothing is usable.
    """
    summary_prompt = 'Today is {}.'.format(formatted_date)
    count = 0
    tried = set()

    def read(results, query_topic):
        nonlocal summary_prompt, count
        for result in results:
            url = result.get('url')
            if not url or url in tried:
                continue
            tried.add(url)
            print_and_write(result)
            try:
                summary_prompt, count = result_piper(summary_prompt, count, query_topic, result, topic_index,
                                                     formatted_date2, articles=articles)
            except Exception as e:
                print_and_write(f'result_piper failed for topic {query_topic}: {e}')
            if count >= 3:
                return

    readable = [l for l in (links or []) if not _unreadable(l.get('url'))]
    if readable:
        print_and_write(f'Reading {len(readable)} links from the story\'s brief first')
        read(readable, topic)
    if count < 3:
        read(_search_with_waits(topic, 9), topic)
    if count < 1:
        read(_search_with_waits(topic, 9, days_prior=3), topic)
    if count < 1:
        rephrased = call_with_default(
            topic,
            topic,
            system_prompt='Please change the following query into a rephrased google search query that can get more relevant results. Please only give the new query and do not give quotation marks.',
            _log_label=f'rephrase-query[slot={topic_index}]',
        )
        query = rephrased.strip("\"").strip('\'').strip('\n')
        print_and_write('new topic:', query)
        read(_search_with_waits(query, 9), query)
    if count < 1:
        from newscaster.llm.errors import LLMRetriesExhaustedError
        raise LLMRetriesExhaustedError(
            f'topic "{topic}" produced 0 articles after all search retries',
            provider='gather', model=f'slot={topic_index}',
        )
    return summary_prompt, count


def _gather_one_topic(topic, topic_index, formatted_date, formatted_date2,
                     follow_up_prompt_text, challenging_follow_up_prompt_text,
                     articles=None, followups=None, links=None):
    """Gather a single topic into a super_summary. Raises LLMError on terminal failure
    so the caller can isolate the slot. Returns the synthesized summary text."""
    print_and_write('\n\n')
    print_and_write('TOPIC:', topic, '\n')
    summary_prompt_alpha = "Given the topic of '" + topic + "', and given the summaries below, please create a long synthesis text that holds as much information about the topic as possible. Do not include information irrelevant  to the topic, like side stories or topics that do not have anything to do with the main story. For example, if the main story is about a fire, if the page also includes a mention of abortion, you should remove it. That being said, your job is to synthesize a cohesive text that includes as much information as possible. I want DEPTH. In addition, it is of the utmost importance that you include the news outlets the stories come from, like CNN, the New York Times, ABC News, NPR, etc. The text below includes article summaries as well as follow-up questions and answers that provide additional context and nuance — be sure to incorporate those insights into the synthesis. Also note that today is " + formatted_date + '.\n\n """'

    summary_prompt2 = "Given the summary below, please refine the information by eliminating any sentences that aren't relevant to the core narrative. However, it's crucial to keep the majority of the information, including all key aspects, background context, and important details tied to the story. Remove any redundant elements but retain all relevant facts, figures, and potential implications. Aim for a summary that is concise yet comprehensive in preserving the essence of the original text." + '\n\n """'
    irrelevance_prompt = 'Is there any information irrelevant to the main story in the below text, like information about upcoming programming or advertisements? For example, if the main story is about a fire, if the page the story was on also includes a mention of abortion, you should remove it. Give a yes or no answer and explain why: \n\n'
    summary_prompt, successful_summary_counter = _collect_articles(
        topic, topic_index, formatted_date, formatted_date2, articles=articles, links=links)

    perplexity_prompt = 'Tell me about this story with as much detail as possible:\n' + topic
    import newscaster.config as _config
    seed_record = None
    if _config.SOURCE_HUNTER_ENABLED:
        try:
            seed_result = answer_with_escalation(
                perplexity_prompt, topic=topic, formatted_date=formatted_date,
                label="Source hunter seed",
            )
            if seed_result.status == "success":
                # Saved with the story's research (2026-10-17) so the fact check can see the seed's
                # pages: a CNBC figure from the seed aired credited to Al Jazeera, uncaught.
                seed_record = {
                    "asker": "Seed lookup", "question": perplexity_prompt, "answer": seed_result.answer,
                    "challenging": False, "iteration": 0, "question_type": "seed", "action": "source_hunter",
                    "reason": "", "memory_guided": False, "adversary_guided": False,
                    "source_hunter_status": seed_result.status, "source_hunter_sources": seed_result.sources,
                }
                summary_prompt = (
                    summary_prompt
                    + "\n\nControlled source-hunter seed context:\n"
                    + seed_result.answer
                )
            else:
                print_and_write(
                    f"Source hunter seed returned {seed_result.status}; "
                    "continuing without seed context"
                )
        except Exception as e:
            print_and_write(f"Source hunter seed failed: {e}; continuing without seed context")
    else:
        print_and_write("Source hunter disabled; continuing without grounded seed context")

    # The research agent's only research tool is the controlled source hunter, so it
    # requires both flags. With the hunter off the agent would otherwise collapse to
    # early termination, so fall back to the fixed follow-up rounds instead.
    if _config.AGENTIC_RESEARCH_ENABLED and _config.SOURCE_HUNTER_ENABLED:
        try:
            adaptive_result = run_adaptive_research(
                topic,
                topic_index,
                formatted_date,
                formatted_date2,
                summary_prompt,
                successful_summary_counter,
                articles=articles,
                followups=followups,
            )
            summary_prompt = adaptive_result.summary_prompt
            successful_summary_counter = adaptive_result.successful_summary_counter
            print_and_write(
                f"Research agent completed slot {topic_index}: {len(adaptive_result.followups)} follow-ups, "
                f"{len(adaptive_result.articles)} articles, reason: {adaptive_result.done_reason or 'complete'}"
            )
        except Exception as e:
            print_and_write(
                f"Research agent failed for slot {topic_index}: {e}; "
                f"falling back to fixed follow-up rounds"
            )
            summary_prompt = _run_follow_up_rounds(
                summary_prompt, follow_up_prompt_text, challenging_follow_up_prompt_text,
                followups=followups, topic=topic, formatted_date=formatted_date,
            )
    else:
        summary_prompt = _run_follow_up_rounds(
            summary_prompt, follow_up_prompt_text, challenging_follow_up_prompt_text,
            followups=followups, topic=topic, formatted_date=formatted_date,
        )

    if seed_record is not None and followups is not None:
        followups.insert(0, seed_record)     # after the research loop, which rewrites this list

    print_and_write('SUPER SUMMARY LENGTH:', len(summary_prompt))

    super_summary = _super_summary_with_retry(
        summary_prompt, summary_prompt_alpha, topic_index
    )
    print_and_write('SUPER SUMMARY ITERATION 1:', super_summary, '\n')

    irrelevance_full_prompt = irrelevance_prompt + super_summary
    irrelevance_answer = call_with_default(
        'no',
        irrelevance_full_prompt,
        _log_label=f'irrelevance-check[slot={topic_index}]',
    )
    print_and_write('IRRELEVANT INFORMATION?:' + irrelevance_answer)
    if 'yes' in irrelevance_answer.lower():
        summary_prompt2_full = summary_prompt2 + super_summary
        refined = call_with_default(
            super_summary,
            summary_prompt2_full,
            mode='standard',
            _log_label=f'super-summary-refinement[slot={topic_index}]',
        )
        super_summary = refined
        print_and_write('SUPER SUMMARY ITERATION 2:', super_summary, '\n')

    super_summary = _augment_with_prior_research(super_summary, formatted_date2)
    return super_summary


def _extract_audience_learned(formatted_date2, tf_result):
    """Extract audience_learned from segment summaries and side story briefs, update ledger."""
    if not tf_result or not isinstance(tf_result, TopicFinderResult):
        return
    ledger = tf_result.ledger
    if not ledger or not ledger.get("arcs"):
        return

    # Main stories: read segment summaries (arc_context is parallel to topics by index)
    for i in range(len(tf_result.topics)):
        summary_path = f"segment_summaries/{formatted_date2}_segment{i}_summary.txt"
        if not os.path.exists(summary_path):
            print_and_write(f"Segment summary not found for audience_learned: {summary_path}")
            continue

        arc_data = tf_result.arc_context[i] if i < len(tf_result.arc_context) else None
        if not arc_data:
            print_and_write(f"No arc found for story slot {i}")
            continue

        slug = arc_data["slug"]
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary_text = f.read()
        except IOError:
            continue

        prompt = AUDIENCE_LEARNED_EXTRACTION_PROMPT.format(
            arc_topic=arc_data.get("topic", slug),
            audience_state=arc_data.get("audience_state", "(first coverage)"),
            summary_text=summary_text,
        )
        try:
            response = get_llm_response(prompt, mode="light")
            parsed = json.loads(response)
            learned = parsed.get("learned", [])
            state = parsed.get("state", "")
            update_audience_learned(ledger, slug, formatted_date2, i, learned, state)
            print_and_write(f"Updated audience_learned for arc '{slug}': {len(learned)} facts")
        except (json.JSONDecodeError, Exception) as e:
            print_and_write(f"Failed to extract audience_learned for '{slug}': {e}")

    # Side stories: use overview briefs
    # The LLM response items are ordered to match the input briefs, so we match by position
    # Only stories that aired: UNVERIFIED briefs are left out of the roundup, so they
    # must not become "the audience learned ...". aired[k] is the slot of prompt item k.
    aired = [j for j, (_h, brief) in enumerate(tf_result.side_story_briefs or [])
             if not brief_is_unverified(brief)]
    if aired:
        _record_side_story_learned(formatted_date2, tf_result.side_story_briefs, aired, ledger)

    save_ledger(ledger)
    print_and_write("Saved ledger after audience_learned extraction")


def _record_side_story_learned(formatted_date2, side_story_briefs, aired, ledger):
    """Record what each aired roundup story told listeners, adding it to what they already knew.

    A roundup mention used to replace the arc's audience_state with its own facts, so a story that had
    led lost its main-segment facts (2026-12-07: 30 facts from the Dec 1 lead became 12 roundup facts).
    aired[k] is the brief slot of prompt item k.
    """
    side_slot_to_slug = {}
    for slug, arc in ledger["arcs"].items():
        for ep in arc.get("episodes", []):
            if ep["date"] == formatted_date2 and ep["coverage"] == "side":
                side_slot_to_slug[ep["coverage_slot"]] = slug
    briefs_text = ""
    for k, j in enumerate(aired):
        oh_headline, oh_brief = side_story_briefs[j]
        prior = (ledger["arcs"].get(side_slot_to_slug.get(j), {}).get("audience_state") or "").strip()
        known = f"What listeners already knew: {prior}\n" if prior else ""
        briefs_text += f"\n--- Story {k + 1} ---\nHeadline: {oh_headline}\n{known}{oh_brief}\n"
    prompt = OVERVIEW_AUDIENCE_LEARNED_PROMPT.format(side_story_briefs=briefs_text)
    try:
        parsed = json.loads(get_llm_response(prompt, mode="light"))
        for k, item in enumerate(parsed):
            if k >= len(aired):
                break
            j = aired[k]
            slug = side_slot_to_slug.get(j)
            if not slug:
                continue
            item_learned = item.get("learned", [])
            prior = (ledger["arcs"][slug].get("audience_state") or "").strip()
            state = str(item.get("state") or "").strip()
            if not state:   # never lose what listeners already knew
                state = "; ".join(x for x in [prior, "; ".join(item_learned)] if x)
            update_audience_learned(ledger, slug, formatted_date2, j, item_learned, state)
            print_and_write(f"Updated audience_learned for side arc '{slug}'")
    except (json.JSONDecodeError, Exception) as e:
        print_and_write(f"Failed to extract side story audience_learned: {e}")


def write_scripts(formatted_date, formatted_date2, formatted_date3, voices_list, tf_result=None):
    """Stage 2: Generate dialogue scripts from segment summaries.

    Idempotent: gated on a completion marker. segments_writer itself will skip
    individual slots whose script files already exist.
    """
    marker_path = "output_scripts/{}_SCRIPTS_COMPLETE.flag".format(formatted_date2)
    if os.path.exists(marker_path):
        print_and_write(f"Scripts already complete for {formatted_date2} (marker exists); skipping")
        return

    print_and_write('gathering stories')
    stories = story_gatherer(formatted_date2)
    successful_topics = headline_maker(stories)

    print_and_write('writing intro segment')
    weather_string = get_daily_temp()
    print_and_write(weather_string)

    intro1, intro2 = intro_writer(formatted_date3, weather_string, successful_topics, formatted_date2, stories)
    outfile = open('output_scripts/{}_intro1.txt'.format(formatted_date2), 'w', encoding='utf-8')
    outfile.write(intro1)
    outfile.close()
    outfile = open('output_scripts/{}_intro2.txt'.format(formatted_date2), 'w', encoding='utf-8')
    outfile.write(intro2)
    outfile.close()
    print_and_write(intro1)
    print_and_write(intro2)

    # arc_context is already a list parallel to topics (slot 0, slot 1, ...)
    arc_context_list = None
    if tf_result and isinstance(tf_result, TopicFinderResult) and tf_result.arc_context:
        arc_context_list = tf_result.arc_context

    print_and_write('writing segments')
    segments_writer(stories, formatted_date2, voices_list, formatted_date, arc_context=arc_context_list)

    # Extract audience_learned after scripts are written (uses segment summaries)
    _extract_audience_learned(formatted_date2, tf_result)

    outro = outro_for()
    outfile = open('output_scripts/{}_outro.txt'.format(formatted_date2), 'w', encoding='utf-8')
    outfile.write(outro)
    outfile.close()

    # Only mark scripts complete if at least one of THIS run's slots produced
    # a segment script. Check explicit slot indices rather than a wildcard glob
    # so we don't count orphan/legacy files from prior runs as success.
    produced_count = sum(
        1 for slot in stories
        if os.path.exists('output_scripts/{}_segment_{}.txt'.format(formatted_date2, slot))
    )
    if produced_count > 0:
        _atomic_write_text(marker_path, formatted_date2)
    else:
        print_and_write(
            f"SCRIPTS WARNING: no segment scripts produced for any slot in {sorted(stories.keys())}; "
            f"NOT writing SCRIPTS_COMPLETE marker so the next run will retry"
        )


def write_opinion_scripts(formatted_date, formatted_date2, formatted_date3, tf_result=None):
    """Stage 2 on an opinion Sunday: the opinion segment, then the intro and outro around it.

    If the writer fails twice the episode still airs, as intro, roundup and outro: main2.bash's
    retries keep the gather files, so they would only fail the same way.
    """
    marker_path = "output_scripts/{}_SCRIPTS_COMPLETE.flag".format(formatted_date2)
    if os.path.exists(marker_path):
        print_and_write(f"Scripts already complete for {formatted_date2} (marker exists); skipping")
        return
    from newscaster import opinion

    piece = None
    for attempt in (1, 2):
        try:
            piece = opinion.write_opinion(formatted_date2, formatted_date)
            break
        except Exception as e:
            print_and_write(f"OPINION FAILURE (attempt {attempt}/2): {e!r:.300}")
    if piece is not None:
        # gather indexed the day before the piece was researched, so its research goes in now
        try:
            print_and_write(f"Indexed {index_day(formatted_date2)} research chunks for the opinion piece")
        except Exception as e:
            print_and_write(f"RAG index_day failed for the opinion piece: {e}; continuing")
    if piece is None:
        print_and_write("OPINION FAILURE: airing the roundup without an opinion piece")
        with open('episode_titles/{}.txt'.format(formatted_date2), 'w', encoding='utf-8') as f:
            f.write("The week's headlines")

    # The roundup airs on Sunday too, so record what it told listeners; skipping this let Monday's show
    # tell a Sunday roundup story again as news (2026-12-07).
    _extract_audience_learned(formatted_date2, tf_result)

    weather_string = get_daily_temp()
    intro1, intro2 = opinion_intro(formatted_date3, weather_string, piece)
    for name, text in (("intro1", intro1), ("intro2", intro2), ("outro", outro_for())):
        _atomic_write_text('output_scripts/{}_{}.txt'.format(formatted_date2, name), text)
    _atomic_write_text(marker_path, formatted_date2)


def make_intro(formatted_date2):
    """The day's intro: 'Off the Wire' when enabled, the classic theme otherwise or if it fails."""
    from newscaster.audio.intro_music import fun_intromaker

    if getattr(_config, 'OFF_THE_WIRE_INTRO_ENABLED', False):
        try:
            from newscaster.audio.off_the_wire import make_intro as off_the_wire_intro
            off_the_wire_intro(formatted_date2)
            return
        except Exception as e:
            print_and_write(f"Off the Wire intro failed ({e!r}); using the classic theme")
    fun_intromaker(formatted_date2)


def make_roundup(formatted_date2):
    """Score the roundup with 'Elsewhere' when enabled; on any failure the plain roundup is used."""
    scored = 'segment_audio/{}_overview_scored.wav'.format(formatted_date2)
    if os.path.exists(scored):
        os.remove(scored)                       # never let assembly pick up a stale one
    if not getattr(_config, 'ROUNDUP_BED_ENABLED', False):
        return
    try:
        from newscaster.audio import roundup_bed
        roundup_bed.make_roundup(formatted_date2)
    except Exception as e:
        print_and_write(f"Elsewhere roundup bed failed ({e!r}); using the plain roundup")
        if os.path.exists(scored):
            os.remove(scored)


def generate_audio(formatted_date2, voices_list):
    """Stage 3: Synthesize speech, add intro and roundup music, and assemble final podcast."""
    from newscaster.audio.tts import text2speech
    from newscaster.audio.assembly import assemble_podcast

    text2speech(formatted_date2, voices_list)
    make_intro(formatted_date2)
    make_roundup(formatted_date2)
    assemble_podcast(formatted_date2)


def _ensure_output_dirs():
    """Create output directories if they don't exist."""
    for d in [
        "segment_summaries", "output_scripts", "output_audio",
        "segment_audio", "stories_chosen", "episode_titles", "logs",
    ]:
        os.makedirs(d, exist_ok=True)


def main():
    _ensure_output_dirs()

    today = date.today()
    formatted_date = today.strftime("%B %d, %Y")
    formatted_date2 = edition.episode_key(today)   # "2026_10_09", or "2026_10_09_pm" for the evening show
    formatted_date3 = format_spoken_date(today)
    voices_list = ['Ethan', 'Chloe', 'Ethan', 'Chloe', 'Grace']

    print_and_write(formatted_date3)

    from newscaster import costs
    try:
        tf_result = gather_news(formatted_date, formatted_date2)
        if getattr(tf_result, "opinion", False):
            write_opinion_scripts(formatted_date, formatted_date2, formatted_date3, tf_result=tf_result)
        else:
            write_scripts(formatted_date, formatted_date2, formatted_date3, voices_list, tf_result=tf_result)
        try:
            from newscaster import review
            review.review_and_revise_scripts(formatted_date2)
        except Exception as e:
            print_and_write(f"Fact-finder gate/editor failed (non-blocking): {e}")
        generate_audio(formatted_date2, voices_list)
    finally:
        costs.write_run_summary(formatted_date2)
