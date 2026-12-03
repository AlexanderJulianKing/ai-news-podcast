from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

from newscaster.edition import EVENING, MORNING, episode_key, key_date
from newscaster.logging import print_and_write

LEDGER_PATH = Path(__file__).resolve().parent.parent / "stories_chosen" / "story_ledger.json"
ARC_EXPIRY_DAYS = 45

_EMPTY_LEDGER = {"schema_version": 1, "last_updated": None, "arcs": {}}


def load_ledger() -> dict:
    """Read ledger JSON, return empty skeleton if missing or corrupt."""
    if not LEDGER_PATH.exists():
        return json.loads(json.dumps(_EMPTY_LEDGER))
    try:
        with LEDGER_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "arcs" not in data:
            print_and_write("Ledger file has unexpected structure; starting fresh")
            return json.loads(json.dumps(_EMPTY_LEDGER))
        return data
    except (IOError, json.JSONDecodeError) as e:
        print_and_write(f"Failed to read ledger ({e}); starting fresh")
        return json.loads(json.dumps(_EMPTY_LEDGER))


def save_ledger(ledger: dict):
    """Write ledger atomically (temp file + os.replace), set last_updated to today."""
    ledger["last_updated"] = date.today().strftime("%Y_%m_%d")
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(LEDGER_PATH.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(ledger, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, str(LEDGER_PATH))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def prune_ledger(ledger: dict) -> dict:
    """Remove arcs with last_covered older than ARC_EXPIRY_DAYS."""
    today = date.today()
    to_remove = []
    for slug, arc in ledger.get("arcs", {}).items():
        last_covered = arc.get("last_covered")
        if not last_covered:
            to_remove.append(slug)
            continue
        last_date = key_date(last_covered)   # morning "2026_10_09" or evening "2026_10_09_pm"
        if last_date is None or (today - last_date).days > ARC_EXPIRY_DAYS:
            to_remove.append(slug)
    for slug in to_remove:
        del ledger["arcs"][slug]
        print_and_write(f"Pruned expired arc: {slug}")
    return ledger


_TOPIC_CHARS = 300


def _led_within(arc: dict, today, days: int) -> bool:
    for episode in arc.get("episodes") or []:
        if episode.get("coverage") == "main":
            led = key_date(str(episode.get("date") or ""))
            if led is not None and (today - led).days <= days:
                return True
    return False


def format_arcs_for_dedup(ledger: dict, window_days: int = 14, led_window_days: int = ARC_EXPIRY_DAYS) -> str:
    """Format active arcs for the repetition remover prompt.

    Lists every arc covered in the last `window_days`, plus, in a short form, any arc that LED the show
    within `led_window_days`. 2026-12-02: with only the 14-day list, the SNAP rule that led on Nov 10 pm
    came back as a "new" lead (as did Google's school AI and the Congo Ebola outbreak), each under a
    second arc with no memory of the first.
    """
    today = date.today()
    lines = []
    for slug, arc in ledger.get("arcs", {}).items():
        last_covered = arc.get("last_covered")
        if not last_covered:
            continue
        last_date = key_date(last_covered)
        if last_date is None:
            continue
        older = (today - last_date).days > window_days
        if older and not _led_within(arc, today, led_window_days):
            continue
        audience_state = arc.get("audience_state", "")
        # Topics often hold a whole research write-up (up to 5,500 characters); the tagger needs only what
        # the story is (2026-11-15: the log was ~108k tokens; cut to 300 characters it tagged the same).
        topic = " ".join(str(arc.get("topic", "")).split())
        if len(topic) > _TOPIC_CHARS:
            topic = topic[:_TOPIC_CHARS].rsplit(" ", 1)[0] + "..."
        recent_main = []
        for episode in arc.get("episodes") or []:
            if episode.get("coverage") != "main":
                continue
            episode_date = str(episode.get("date") or "").strip()
            headline = str(episode.get("headline") or "").strip()
            if episode_date and headline:
                recent_main.append((episode_date, headline))
        recent_main.sort(key=lambda item: item[0])
        recent_main_text = "; ".join(
            f"{episode_date}: {headline[:140]}"
            for episode_date, headline in recent_main[-5:]
        ) or "none"
        line = f"[ARC: {slug}] Topic: {topic} | Last covered: {last_covered} | Recent main coverage: {recent_main_text}"
        if not older:   # the older, led arcs keep the list short: what the story is and when it led
            line += f" | Audience knows: {audience_state}"
        lines.append(line)
    return "\n".join(lines)


def _generate_slug_fallback(headline: str) -> str:
    """Generate a deterministic slug from the first 4 words of a headline."""
    words = re.sub(r"[^a-z0-9\s]", "", headline.lower()).split()
    return "_".join(words[:4]) if words else "unknown_story"


def create_arc(ledger, headline, coverage, coverage_slot, date_str, topic_summary) -> str:
    """Create a new arc entry. Returns the slug."""
    from newscaster.llm import call_with_default
    from newscaster.prompts import SLUG_GENERATION_PROMPT

    fallback_slug = _generate_slug_fallback(headline)
    slug_response = call_with_default(
        fallback_slug,
        f"Headline: {headline}",
        system_prompt=SLUG_GENERATION_PROMPT, mode="light",
        _log_label=f'slug-generation[{headline[:40]}]',
    )
    slug = slug_response.strip().lower().replace(" ", "_")
    slug = re.sub(r"[^a-z0-9_]", "", slug)
    if not slug:
        slug = fallback_slug

    # Handle slug collisions
    base_slug = slug
    counter = 2
    while slug in ledger["arcs"]:
        slug = f"{base_slug}_{counter}"
        counter += 1

    ledger["arcs"][slug] = {
        "slug": slug,
        "topic": topic_summary or headline,
        "first_covered": date_str,
        "last_covered": date_str,
        "episodes": [
            {
                "date": date_str,
                "coverage": coverage,
                "coverage_slot": coverage_slot,
                "headline": headline,
                "audience_learned": [],
            }
        ],
        "audience_state": "",
    }
    return slug


def update_arc(ledger, slug, headline, coverage, coverage_slot, date_str):
    """Upsert episode entry, keyed by date + coverage_slot to prevent duplicates."""
    arc = ledger["arcs"].get(slug)
    if not arc:
        print_and_write(f"update_arc: slug '{slug}' not found in ledger")
        return

    # Check for existing episode with same date + coverage_slot (idempotent)
    for ep in arc["episodes"]:
        if ep["date"] == date_str and ep["coverage_slot"] == coverage_slot:
            ep["headline"] = headline
            ep["coverage"] = coverage
            arc["last_covered"] = date_str
            return

    arc["episodes"].append({
        "date": date_str,
        "coverage": coverage,
        "coverage_slot": coverage_slot,
        "headline": headline,
        "audience_learned": [],
    })
    arc["last_covered"] = date_str


def update_audience_learned(ledger, slug, date_str, coverage_slot, learned_bullets, new_audience_state):
    """Find episode by date + coverage_slot, set audience_learned, update audience_state."""
    arc = ledger["arcs"].get(slug)
    if not arc:
        return
    for ep in arc["episodes"]:
        if ep["date"] == date_str and ep["coverage_slot"] == coverage_slot:
            ep["audience_learned"] = learned_bullets
            break
    arc["audience_state"] = new_audience_state


# Continuation tags the dedup stage can attach to a headline. UPDATE and MAJOR
# ESCALATION come from the tagger LLM. SIDE-COVERED is applied afterwards in code
# (apply_coverage_depth) for arcs the audience only ever heard in the roundup.
SIDE_COVERED_TAG = "SIDE-COVERED"
DEVELOPMENT_TAG = "DEVELOPMENT"
ARC_TAG_TYPES = ("UPDATE", "MAJOR ESCALATION", SIDE_COVERED_TAG, DEVELOPMENT_TAG)
_TAG_ALTERNATION = "|".join(re.escape(tag) for tag in ARC_TAG_TYPES)


def find_matching_arc(headline: str):
    """Parse [UPDATE: slug], [MAJOR ESCALATION: slug] or [SIDE-COVERED: slug] from headline.

    Returns (tag_type, slug) or None.
    """
    match = re.match(r"\[(" + _TAG_ALTERNATION + r"):\s*([^\]]+)\]", headline)
    if match:
        return (match.group(1), match.group(2).strip())
    return None


def strip_arc_tags(headline: str) -> str:
    """Remove [UPDATE: slug] / [MAJOR ESCALATION: slug] / [SIDE-COVERED: slug] prefixes."""
    cleaned = re.sub(r"\[(" + _TAG_ALTERNATION + r"):\s*[^\]]+\]\s*", "", headline)
    # Also strip old-style tags without slugs
    for tag_type in ARC_TAG_TYPES:
        cleaned = cleaned.replace(f"[{tag_type}]", "")
    return cleaned.strip()


def arc_has_main_coverage(arc: dict) -> bool:
    """True if any episode of this arc ran as a full segment."""
    return any((ep or {}).get("coverage") == "main" for ep in (arc or {}).get("episodes") or [])


def _parse_ledger_date(value):
    return key_date(value)


def last_main_date(arc: dict):
    """Date of the arc's most recent full segment, or None."""
    dates = [
        _parse_ledger_date(ep.get("date")) for ep in (arc or {}).get("episodes") or []
        if (ep or {}).get("coverage") == "main"
    ]
    dates = [d for d in dates if d]
    return max(dates) if dates else None


def apply_coverage_depth(tagged_text: str, ledger: dict, today=None, recovery_days=None):
    """Turn the tagger's [UPDATE: slug] into the eligibility the ledger actually supports.

    The tagger only judges sameness. What the audience has heard lives in the ledger:
    - no full segment yet          -> [SIDE-COVERED: slug]  (a roundup sentence is not coverage)
    - led, but recovery_days+ ago  -> [DEVELOPMENT: slug]   (may lead again on a big enough development)
    - led within recovery_days     -> [UPDATE: slug]        (still barred; MAJOR ESCALATION is the only way back)
    Before this, one roundup mention locked a story out for good, and a story that led
    once was barred for 45 days however large the follow-up: over Aug 1 - Sep 15 the
    top-scored story was ineligible on 21 of 46 mornings, 13 of them a live war.
    MAJOR ESCALATION and unknown slugs are untouched. Returns (text, counts).
    """
    arcs = (ledger or {}).get("arcs") or {}
    today = today or date.today()
    if recovery_days is None:
        from newscaster import config as _config  # lazy: dedup is imported early
        recovery_days = getattr(_config, "MAIN_RECOVERY_DAYS", 2)
    counts = {"side_covered": 0, "development": 0}

    def _swap(match):
        slug = match.group(1).strip()
        arc = arcs.get(slug)
        if arc is None:
            return match.group(0)
        if not arc_has_main_coverage(arc):
            counts["side_covered"] += 1
            return f"[{SIDE_COVERED_TAG}: {slug}]"
        last = last_main_date(arc)
        if last is not None and (today - last).days >= recovery_days:
            counts["development"] += 1
            return f"[{DEVELOPMENT_TAG}: {slug}]"
        return match.group(0)

    text = re.sub(r"\[UPDATE:\s*([^\]]+)\]", _swap, tagged_text or "")
    return text, counts


def format_coverage_notes(headline_arc_map: dict, ledger: dict, today=None) -> str:
    """One line per SIDE-COVERED or DEVELOPMENT arc in today's pool.

    SIDE-COVERED: how often it has recurred in the roundup (the persistence signal an
    editor uses). DEVELOPMENT: when it last led and what the audience already knows,
    so the judge can weigh what is actually new. Returns "" when nothing applies.
    """
    arcs = (ledger or {}).get("arcs") or {}
    today = today or date.today()
    lines, seen = [], set()
    for tag_type, slug in (headline_arc_map or {}).values():
        if slug in seen or tag_type not in (SIDE_COVERED_TAG, DEVELOPMENT_TAG):
            continue
        arc = arcs.get(slug) or {}
        side_dates = sorted({
            str(ep.get("date")) for ep in arc.get("episodes") or []
            if ep.get("coverage") == "side" and ep.get("date")
        })
        if tag_type == SIDE_COVERED_TAG:
            if not side_dates:
                continue
            n = len(side_dates)
            span = f"{side_dates[0]} to {side_dates[-1]}" if n > 1 else side_dates[0]
            lines.append(f"- {slug}: {n} side-story mention{'s' if n != 1 else ''} ({span}); never a full segment.")
        else:
            last = last_main_date(arc)
            if last is None:
                continue
            ago = (today - last).days
            since = sum(1 for d in side_dates if _parse_ledger_date(d) and _parse_ledger_date(d) > last)
            knows = " ".join(str(arc.get("audience_state") or "").split())[:400] or "(no summary recorded)"
            lines.append(
                f"- {slug}: last led {last.strftime('%Y_%m_%d')} ({ago} days ago)"
                + (f", {since} roundup mention{'s' if since != 1 else ''} since" if since else "")
                + f". Audience already knows: {knows}"
            )
        seen.add(slug)
    return "\n".join(lines)


# --- Arc-identity recovery -------------------------------------------------
# The dedup tagger reliably tags recurring headlines with [UPDATE: slug] /
# [MAJOR ESCALATION: slug], but the downstream selection prompts strip that
# prefix, so find_matching_arc() (which only parses the prefix) never recovers
# the slug. These helpers rebuild the {clean headline -> (tag, slug)} map from
# the tagger's own output and recover it for a chosen headline that may have
# been de-tagged and lightly rephrased by the selection LLMs.

# Words too common to carry topic identity; dropped before fuzzy comparison.
_HEADLINE_STOPWORDS = frozenset({
    "the", "a", "an", "of", "to", "in", "on", "and", "for", "as", "is", "are",
    "at", "by", "with", "from", "its", "it", "after", "amid", "over", "into",
    "his", "her", "their", "new",
})

# Fuzzy fallback is deliberately strict: a wrong match injects the wrong
# audience_state (worse than no match), so we only accept near-identical or
# clear subset/superset headlines.
_FUZZY_OVERLAP_THRESHOLD = 0.8
_FUZZY_MIN_SHARED_TOKENS = 3


def _normalize_headline_words(headline: str) -> list:
    """Lowercase, drop the arc tag and punctuation, return the word list."""
    cleaned = strip_arc_tags(headline or "")
    cleaned = re.sub(r"[^a-z0-9 ]", " ", cleaned.lower())
    return cleaned.split()


def _headline_key(headline: str) -> str:
    """Whitespace-normalized, punctuation-free, lowercase key for exact matching."""
    return " ".join(_normalize_headline_words(headline))


def _content_tokens(headline: str) -> set:
    """Distinctive content tokens (stopwords removed, trailing plural 's' folded)."""
    return {
        w.rstrip("s")
        for w in _normalize_headline_words(headline)
        if w not in _HEADLINE_STOPWORDS and len(w) > 2
    }


_ARC_TAG_RE = re.compile(r"\[(" + _TAG_ALTERNATION + r"):\s*([^\]]+)\]")


def build_headline_arc_map(tagged_text: str) -> dict:
    """Parse the dedup tagger's output into {clean-headline-key: (tag_type, slug)}.

    Reads all three tag types (UPDATE / MAJOR ESCALATION / SIDE-COVERED), so it must
    run after apply_coverage_depth to see the depth-adjusted verdicts.

    Tagger output may carry markdown — bullets ('* **'),
    headings ('### **2.'), bold, numbering — so a tag is almost never at the
    literal start of a line. We therefore find every [UPDATE: slug] /
    [MAJOR ESCALATION: slug] tag wherever it sits, and take its headline as the
    text running from the end of that tag up to the NEXT tag or the next newline,
    whichever comes first (so neighbouring untagged headlines aren't swallowed and
    several tagged items crammed onto one line each get their own entry).

    This only reads the tagger's own verdicts; it does not decide sameness — that
    judgment stays with the tagger.
    """
    text = tagged_text or ""
    matches = list(_ARC_TAG_RE.finditer(text))
    mapping = {}
    for idx, m in enumerate(matches):
        tag_type, slug = m.group(1), m.group(2).strip()
        if not slug:
            continue
        start = m.end()
        next_tag = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        nl = text.find("\n", start)
        next_nl = nl if nl != -1 else len(text)
        headline_text = text[start:min(next_tag, next_nl)]
        key = _headline_key(headline_text)
        if key:
            mapping[key] = (tag_type, slug)
    return mapping


def build_new_headline_keys(tagged_text: str) -> set:
    """Keys of the pool headlines the tagger left untagged, i.e. judged NEW.

    The tagger saw every pool line next to the tracked arcs (their recent main
    coverage and what the audience knows) and returned one verdict per line. A line
    with no tag is a "new" verdict (or, rarely, a line the tagger never answered,
    which tag_pool logs as undecided). Same line filter as the tagger's own.
    """
    keys = set()
    for line in (tagged_text or "").split("\n"):
        if len(line.strip()) <= 20 or _ARC_TAG_RE.search(line):
            continue
        key = _headline_key(line)
        if key:
            keys.add(key)
    return keys


def tagger_judged_new(headline: str, new_headline_keys) -> bool:
    """True when the chosen headline is (exactly or near-verbatim) a pool line the tagger judged NEW."""
    if not new_headline_keys:
        return False
    return recover_arc_for_headline(headline, dict.fromkeys(new_headline_keys, True)) is not None


def recover_arc_for_headline(headline: str, headline_arc_map: dict, threshold: float = _FUZZY_OVERLAP_THRESHOLD):
    """Recover (tag_type, slug) for a chosen, possibly de-tagged headline.

    Exact normalized match first; then a strict overlap-coefficient fuzzy match
    against the (small) set of tagged headlines. Returns None when nothing clears
    the bar — the caller then creates a fresh arc, exactly as before this fix.
    """
    if not headline_arc_map:
        return None
    key = _headline_key(headline)
    if not key:
        return None
    if key in headline_arc_map:
        return headline_arc_map[key]

    chosen_tokens = _content_tokens(headline)
    if len(chosen_tokens) < _FUZZY_MIN_SHARED_TOKENS:
        return None
    best_info = None
    best_overlap = 0.0
    for cand_key, info in headline_arc_map.items():
        cand_tokens = _content_tokens(cand_key)
        if not cand_tokens:
            continue
        shared = chosen_tokens & cand_tokens
        if len(shared) < _FUZZY_MIN_SHARED_TOKENS:
            continue
        # Overlap coefficient: rewards subset/superset rephrasings without
        # penalizing length differences the way Jaccard would.
        overlap = len(shared) / min(len(chosen_tokens), len(cand_tokens))
        if overlap > best_overlap:
            best_overlap = overlap
            best_info = info
    return best_info if best_overlap >= threshold else None


def _arc_description(slug: str, arc: dict) -> str:
    """A short description plus the last three headlines that aired on the arc, newest last.

    2026-11-01: arcs that began as a roundup item store their whole first research brief as the topic
    (the median such topic is 3,575 characters, never updated). Judging against those, the fallback filed
    a PHP flaw and a Russian influence campaign under ai_safety_cyberattacks, whose September brief
    mentions cyberattacks and Russian propaganda. A replay of its 121 recorded decisions with this
    description kept all 32 genuine matches and rejected both.
    """
    episodes = sorted(arc.get("episodes") or [], key=lambda e: e.get("date", ""))
    topic = " ".join((arc.get("topic") or "").split())
    if not topic or topic.upper().startswith("FINDINGS") or len(topic) > 400:
        topic = episodes[0].get("headline", "") if episodes else ""
    topic = topic[:300] or slug.replace("_", " ")
    aired = "; ".join(f"{e.get('date')}: {(e.get('headline') or '')[:140]}" for e in episodes[-3:])
    return f"{topic}\n    aired: {aired or 'none yet'}"


def _build_arc_candidates(headline_arc_map: dict, ledger: dict) -> dict:
    """{slug: (tag_type, description)} for the day's tagged arcs, deduped by slug (see _arc_description)."""
    candidates = {}
    for tag_type, slug in (headline_arc_map or {}).values():
        if slug in candidates:
            continue
        arc = (ledger or {}).get("arcs", {}).get(slug) or {}
        candidates[slug] = (tag_type, _arc_description(slug, arc))
    return candidates


def _parse_arc_slug(response: str, candidate_slugs) -> str | None:
    """Return the single candidate slug named in the response, else None.

    Zero or multiple matches both yield None — the safe (no-link) outcome.
    """
    text = (response or "").lower()
    hits = [s for s in candidate_slugs if re.search(r"\b" + re.escape(s.lower()) + r"\b", text)]
    return hits[0] if len(hits) == 1 else None


def llm_recover_arc(headline: str, headline_arc_map: dict, ledger: dict):
    """Scoped LLM fallback for heavy paraphrases the string matcher misses.

    Asks one cheap light-model call to match the headline to exactly one of the
    day's tracked arcs, or NONE. Gated by a token-overlap pre-filter so clearly
    unrelated (brand-new) headlines never pay for the call. Returns (tag, slug)
    only on a confident, in-candidate match; None otherwise.
    """
    candidates = _build_arc_candidates(headline_arc_map, ledger)
    if not candidates:
        return None

    # Cheap gate: only consult the LLM when the headline shares a distinctive
    # token with some candidate (its topic or slug words). A brand-new story
    # shares nothing and short-circuits to None without a wasted NONE call.
    chosen_tokens = _content_tokens(headline)
    if not chosen_tokens:
        return None

    def _candidate_tokens(slug, topic):
        return _content_tokens(topic) | _content_tokens(slug.replace("_", " "))

    if not any(chosen_tokens & _candidate_tokens(slug, topic) for slug, (_t, topic) in candidates.items()):
        return None

    from newscaster.llm import call_with_default  # lazy: avoids import cycle
    from newscaster.prompts import ARC_MATCH_PROMPT

    listing = "\n".join(f"- {slug}: {topic}" for slug, (_t, topic) in candidates.items())
    user_prompt = f"Tracked stories:\n{listing}\n\nHeadline: {strip_arc_tags(headline).strip()}\n\nAnswer:"
    response = call_with_default(
        "NONE", user_prompt, system_prompt=ARC_MATCH_PROMPT, mode="light",
        _log_label=f"arc-match[{strip_arc_tags(headline).strip()[:40]}]",
    )
    slug = _parse_arc_slug(response, list(candidates.keys()))
    if slug:
        # Logged so an audit can see which step attached an arc (2026-11-01: the Oct 22/24
        # attachments had to be inferred by elimination because this answer was never logged).
        print_and_write(f'Arc match (LLM fallback): "{strip_arc_tags(headline).strip()[:80]}" -> {slug}')
        return (candidates[slug][0], slug)
    return None


def resolve_arc_identity(headline: str, headline_arc_map: dict, ledger: dict = None, *, use_llm: bool = True,
                         new_headline_keys=None):
    """Full arc-identity resolution: deterministic string match first, then the
    scoped LLM fallback for paraphrases, then any tag that survived on the
    headline. Returns (tag_type, slug) or None.

    The LLM fallback exists to recover the tagger's verdict for a headline the
    selection LLMs reworded. It must not overrule the tagger: when the chosen
    headline is itself a pool line the tagger judged NEW (new_headline_keys), the
    answer is None. On 2026-10-22 evening and 2026-10-24 morning the fallback
    attached a PHP-flaw story and a Russian-influence story, both judged NEW by
    the tagger, to ai_safety_cyberattacks, and both aired as false follow-ups.
    """
    info = recover_arc_for_headline(headline, headline_arc_map)
    if info:
        return info
    if tagger_judged_new(headline, new_headline_keys):
        print_and_write(
            f'Arc match skipped: the tagger judged "{strip_arc_tags(headline).strip()[:60]}" a new story'
        )
        return None
    if use_llm:
        info = llm_recover_arc(headline, headline_arc_map, ledger)
        if info:
            return info
    return find_matching_arc(headline)


def load_recent_story_descriptions(window_days: int = 7):
    """Return aggregated summaries of recent stories for deduping."""
    history_entries = []
    base_dir = Path(__file__).resolve().parent.parent / "stories_chosen"
    today_date = date.today()
    current_key = episode_key(today_date)
    keys = []
    for offset in range(0, window_days + 1):
        day = today_date - timedelta(days=offset)
        for edition_name in (EVENING, MORNING):
            key = episode_key(day, edition_name)
            if key < current_key:           # earlier shows only: tonight sees this morning
                keys.append(key)
    for date_key in keys:
        summary_path = base_dir / f"{date_key}_story_summaries.json"
        if summary_path.exists():
            try:
                with summary_path.open("r", encoding="utf-8") as handle:
                    day_payload = json.load(handle)
                if not isinstance(day_payload, dict):
                    print_and_write('Skipping unexpected summary payload structure', str(summary_path))
                    continue
                stories = day_payload.get("stories", [])
                if not isinstance(stories, list):
                    print_and_write('Skipping malformed stories list in summary payload', str(summary_path))
                    continue
                for story in stories:
                    if not isinstance(story, dict):
                        continue
                    headline = (story.get("headline") or "").strip()
                    summary = (story.get("summary") or "").strip()
                    if summary and headline:
                        history_entries.append(f"{headline}: {summary}")
                    elif summary:
                        history_entries.append(summary)
                    elif headline:
                        history_entries.append(headline)
                continue
            except (IOError, json.JSONDecodeError):
                pass
        fallback_path = base_dir / f"{date_key}_stories_chosen.txt"
        if fallback_path.exists():
            try:
                with fallback_path.open("r", encoding="utf-8") as handle:
                    content = handle.read().strip()
                if content:
                    history_entries.append(content)
            except IOError:
                pass
    if not history_entries:
        return "", False
    return "\n".join(history_entries), True


def summarize_story_for_archive(headline: str, context: str) -> str:
    """Produce a short summary used to detect future duplicates."""
    # Lazy import to avoid circular dependency at module load time
    from newscaster.llm import call_with_default

    headline = (headline or "").strip()
    context = (context or "").strip()
    summary_prompt = (
        "You maintain a log of stories already covered. Given the headline and context, "
        "write a neutral two-sentence summary capturing the core event and why it matters. "
        "Do not add commentary beyond the facts."
    )
    input_payload = f"Headline: {headline}\nContext:\n{context}"
    summary = call_with_default(
        context or headline,
        input_payload, system_prompt=summary_prompt, mode="light",
        _log_label=f'archive-summary[{headline[:40]}]',
    )
    summary = (summary or "").strip()
    if not summary:
        summary = headline
    return summary
