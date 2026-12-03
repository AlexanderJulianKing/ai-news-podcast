import json
import re

from newscaster.logging import print_and_write, write_jsonl_log

_NOTE_RE = re.compile(r"[ \t]*\[\[\s*NOTE\s*:(.*?)\]\][ \t]*\n?", re.S | re.I)


def extract_producer_notes(text, where=""):
    """Remove [[NOTE: ...]] remarks a writer left for the producers, and log them (logs/producer_notes.jsonl).

    2026-10-24: given "earlier coverage" of a different story, the script writer explained itself in a
    line of the script ("Note: The update context describes ... I've written this as a standalone
    report") and Ethan read it on air. The writers now have this channel for such remarks instead.
    """
    notes = []

    def take(m):
        notes.append(" ".join(m.group(1).split()))
        return ""
    clean = _NOTE_RE.sub(take, text or "")
    for note in notes:
        print_and_write(f"PRODUCER NOTE [{where}]: {note}")
        write_jsonl_log("producer_notes", {"where": where, "note": note})
    return clean.strip()


def drop_repeated_answer(text, where=""):
    """Drop paragraphs that repeat an earlier one (same opening 80 characters, or the same short line).

    2026-11-12 pm: the roundup writer returned its whole answer twice (header, four stories, notes),
    and both copies aired; the first such case in 290 roundups. Keeps the first copy of each paragraph.
    """
    parts = re.split(r"(\n[ \t]*\n\s*)", text or "")
    seen, dropped = set(), 0
    pieces = [("", parts[0])] + [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    kept = []
    for sep, para in pieces:
        norm = re.sub(r"\W+", " ", para.lower()).strip()
        key = norm[:80] if len(norm.split()) >= 8 else norm
        if key and key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(sep + para)
    if dropped:
        print_and_write(f"REPEATED TEXT [{where}]: dropped {dropped} paragraph(s) that repeated earlier ones")
    return "".join(kept).strip()


# Phrases in which a writer talks about its own research material instead of the world.
_SOURCE_TALK = re.compile(
    r"\b(?:the )?information available (?:does|did|doesn['\u2019]t|didn['\u2019]t|for this|to this)"
    r"|\bavailable (?:for|to) this (?:broadcast|program|report|episode)"
    r"|\bin the (?:information|reporting|material|sources|coverage|announcements?) available\b"
    r"|\bin the available (?:information|reporting|material|sources|coverage|announcements?)\b"
    r"|\bthe available (?:information|reporting|material|sources|coverage) (?:does|did|doesn['\u2019]t|didn['\u2019]t)",
    re.I)


def drop_source_talk(text, where=""):
    """Drop sentences in which the roundup writer describes its own sources.

    2026-12-01: "The vote's outcome has not been announced in the information available for this
    broadcast." aired, and that evening "the information available does not specify funeral
    arrangements". Six roundups in five weeks had such a line; each only says what the research lacked.
    """
    dropped = []

    def clean(paragraph):
        sentences = re.split(r"(?<=[.!?])[ \t]+", paragraph)
        kept = [s for s in sentences if not _SOURCE_TALK.search(s) or dropped.append(s)]
        return " ".join(kept)
    parts = re.split(r"(\n[ \t]*\n\s*)", text or "")
    out = "".join(part if i % 2 else clean(part) for i, part in enumerate(parts))
    for sentence in dropped:
        print_and_write(f"SOURCE TALK [{where}]: dropped \"{sentence.strip()}\"")
    return out.strip()


def text_cleaner(text):
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", " - ")
    text = text.replace("\u2026", "...")

    def _swap_double_quotes(match: re.Match) -> str:
        inner = match.group(1)
        return f"'{inner}'"

    text = re.sub(r'"([^"\n]*?)"', _swap_double_quotes, text)
    if '"' in text:
        text = text.replace('"', "'")
    text = re.sub(r"'{2,}", "'", text)

    text = text.replace('quote quote', 'quote')
    text = text.replace('quote, quote', 'quote')
    text = re.sub('former president donald trump', 'President Donald Trump', text, flags=re.IGNORECASE)
    text = re.sub('former president trump', 'President Trump', text, flags=re.IGNORECASE)
    text = re.sub('former US president trump', 'President Trump', text, flags=re.IGNORECASE)
    text = re.sub('former US president donald trump', 'President Trump', text, flags=re.IGNORECASE)

    text = text.replace("\u200B", "").replace("\u00A0", " ").replace("\u00AD", "")

    # Google Cloud TTS reads "P." as "page" and "A." as a spelled-out letter,
    # so "5 P.M." comes out as "five page M". Normalize the time suffixes.
    text = re.sub(r'\b([PpAa])\.\s*([Mm])\.?', lambda m: m.group(1).upper() + m.group(2).upper(), text)

    return text


def find_quoted_strings(input_string):
    pattern = r'"(.*?)"|\'(.*?)\''
    matches = re.findall(pattern, input_string)
    return [match[0] or match[1] for match in matches]


GROUNDING_FALSE_NEGATIVE_PHRASES = (
    "no indication that",
    "no evidence that",
    "no such announcement",
    "has not issued",
    "there is no indication",
    "there have been no reports",
)


def _grounded_response_needs_retry(response_text: str) -> bool:
    if not response_text:
        return True
    text = response_text.strip()
    if not text:
        return True
    if text.upper().startswith('UNVERIFIED'):
        return True
    lowered = text.lower()
    return any(phrase in lowered for phrase in GROUNDING_FALSE_NEGATIVE_PHRASES)


def extract_json(text: str, want: type = dict):
    """Extract a JSON value from possibly-fenced LLM output.

    Strips a leading ``` / ```json fence, then parses the substring spanning the
    first opening to the last closing bracket of the wanted kind (``list`` -> [],
    anything else -> {}). Raises ``ValueError`` when no such bracket span exists;
    ``json.JSONDecodeError`` propagates when the span is not valid JSON. Callers
    decide how to handle failure (return [] / None) and check the parsed type.
    """
    opener, closer = ("[", "]") if want is list else ("{", "}")
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    start = raw.find(opener)
    end = raw.rfind(closer)
    if start == -1 or end == -1 or end < start:
        kind = "array" if want is list else "object"
        raise ValueError(f"text did not contain a JSON {kind}")
    return json.loads(raw[start:end + 1])
