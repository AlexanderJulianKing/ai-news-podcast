import sys
import io
from typing import Dict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def load_keys(key_filename: str = "keys.txt") -> Dict[str, str]:
    """Load API keys from the given file into a dictionary."""
    key_path = (PROJECT_ROOT / key_filename).resolve()
    keys: Dict[str, str] = {}
    if not key_path.exists():
        raise FileNotFoundError(f"Key file not found at {key_path}")
    with key_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            name, value = line.split(":", 1)
            keys[name.strip()] = value.strip()
    return keys


def require_key(keys: Dict[str, str], name: str) -> str:
    """Return a key value or raise a clear error if it's missing."""
    value = keys.get(name)
    if not value:
        raise RuntimeError(f"Missing '{name}' entry in keys.txt")
    return value


KEYS = None
TINYFISH_API_KEY = None
GOOGLE_GENAI_API_KEY = None
ANTHROPIC_API_KEY = None
OPENROUTER_API_KEY = None
GOOGLE_SEARCH_API_KEY = None
OPENWEATHERMAP_API_KEY = None
GOOGLE_CSE_ID = None

MAX_RETRIES = 5
INITIAL_RETRY_DELAY = 5
_SECOND = 1000

# Backup when a tier fails its retries. GPT-6 Sol from 2026-09-23, GPT-6.1 Sol from 2026-10-02.
FALLBACK_MODEL = "openai/gpt-6.1-sol"
FALLBACK_REASONING_EFFORT = "low"

# --- LLM mode routing ---
LIGHT_MODEL = "gemini-3.1-flash-lite"
# Gemini goes through Vertex AI on the Cloud project that bills Chirp, not the AI Studio key, whose
# prepaid credit ran out ~2026-10-26 (Alex, 2026-11-12: no separate prepaid balance). The light jobs
# moved to Haiku 5.5 the same day; LIGHT_MODEL is only the catch-all for unknown modes now.
GEMINI_VIA_VERTEX = True
VERTEX_PROJECT = "newscaster1"
VERTEX_LOCATION = "global"           # the Gemini 3.x models are only served from "global"
GOOGLE_CLOUD_CREDENTIALS = "newscaster1-03dc16232821.json"   # service account, also used by Chirp
# GPT-6 Luna replaced Gemma 4 31B (standard) and GLM 5.2 (advanced) on 2026-09-23, after a blind
# pairwise test on 107 real production inputs (benchmarks/tier_swap/): better on research answers
# and the faithfulness check, about 13x cheaper than GLM, a little dearer than Gemma.
STANDARD_MODEL = "openai/gpt-6-luna"
STANDARD_REASONING_EFFORT = "low"
ADVANCED_MODEL = "openai/gpt-6-luna"
ADVANCED_REASONING_EFFORT = "medium"
HEAVY_MODEL = "claude-opus-5-6"   # from 2026-12-21; same price as Opus 5.5
# Opus 5.6 refuses more cryptography and AI-research requests than 5.5 (Anthropic's migration guide,
# 2026-12-21), and the show covers both. A refused request goes once to a model Anthropic permits as its
# fallback, before the router's retries and the GPT backup.
CLAUDE_REFUSAL_FALLBACK = {"claude-opus-5-6": "claude-opus-5-5", "claude-sonnet-5-6": "claude-sonnet-5-5"}
# Opus effort for routine judgment calls (router mode "routine"): the research
# controller, the AI-watch filter and the fact-check editor's proposals. Triage,
# Tier 3 picks and segment scripts stay on "heavy" (effort high). 2026-10-02.
ROUTINE_EFFORT = "medium"
# The research controller (router mode "controller") on Sonnet 5.6, a trial from 2026-12-27 at Alex's
# request: half Opus's price ($2/$10), about $0.38 a show saved. Effort stays medium. Back to Opus:
# set CONTROLLER_MODEL = HEAVY_MODEL.
CONTROLLER_MODEL = "claude-sonnet-5-6"
CONTROLLER_EFFORT = "medium"
# Headline triage (Tier 1 and 1B, 2026-11-15): replayed on 10 real calls, low effort matched a high run's
# shortlist as often as a second high run did; ~15% cheaper. Its ~10k output tokens are the scored list.
TRIAGE_EFFORT = "low"
# Router mode "haiku": article summaries and the background-fact check (2026-10-10).
# Blind tests on real calls, judged by Opus subagents and by Codex (GPT-6 Astra):
# summaries Haiku 11-0 / 12-3, fact check 3-0 / 3-0 (rest ties). The judges split along
# lab lines on Luna's other jobs, so those stay on Luna. Same per-token price as Luna;
# Haiku is paid from the Anthropic API credit. Luna answers if Haiku fails.
HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_EFFORT = "low"
# The adversary vets Opus's script edits and challenges the research loop; it also sets the
# search fallback model below. GPT-6.1 Sol from 2026-10-02 (GPT-6 Sol from 09-23, GPT-5.5 before).
ADVERSARY_MODEL = "openai/gpt-6.1-sol"
ADVERSARY_REASONING_EFFORT = "high"
TOOL_LIGHT_STANDARD_MODEL = "gemini-3-flash-preview"
TOOL_PLUS_HEAVY_MODEL = "gemini-3.1-pro-preview"

# --- Search provider routing ---
# TinyFish from 2026-09-29: free within its rate limits, and in a blind comparison on the 32 real
# lookups of Sept 24-25 its results gave better research answers than Google's, 25-7
# (benchmarks/agentic_search/). Google's Custom Search JSON API costs $5 per 1,000 searches past
# 100 a day (the tool loop makes 300+) and shuts down on 2027-01-01; until then it is the backup.
SEARCH_PROVIDER = "tinyfish"
# Backup when TinyFish errors or comes back empty. Anthropic web search from 2026-10-13
# (Haiku 5.5 runs one search; ~$0.012 each from the API credit): Google's Custom Search JSON
# API shuts down on 2027-01-01. google_cse still works if selected.
SEARCH_FALLBACK_PROVIDER = "anthropic_web"
SEARCH_FALLBACK_ON_EMPTY = True
SEARCH_OPENROUTER_MODEL = ADVERSARY_MODEL
# Web-search briefs (Tier 2 memos, background fact checks) moved to GPT-6 Luna on 2026-09-23 after a
# blind test on 48 real questions (benchmarks/tier_swap/run_web_brief.py): Tier 2 19-4, fact checks 11-7.
WEB_BRIEF_MODEL = "openai/gpt-6-luna"
SEARCH_OPENROUTER_ENGINE = "parallel"
SEARCH_OPENROUTER_MAX_RESULTS = 8

# --- Audit logging ---
LLM_AUDIT_LOG_ENABLED = True
LLM_AUDIT_LOG_PROMPTS = True
LLM_AUDIT_LOG_RESPONSES = False  # response bodies bloat logs on the Pi; prompts still captured
SEARCH_AUDIT_LOG_ENABLED = True
SOURCE_HUNTER_AUDIT_LOG_ENABLED = True

# --- RAG / embeddings tunables ---
# 2026-11-12: gemini-embedding-001, because Vertex AI won't serve gemini-embedding-2 to the project
# (404 in every region tried); the index was re-embedded with -001 the same day.
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 1536                     # pinned; changing requires a full re-embed
RAG_TOP_K = 6                        # chunks retrieved per refine
# Cosine floor; below -> inject nothing. 0.65 under gemini-embedding-2 let 2.6% of different-story
# chunk pairs through; 0.76 under -001 lets 2.4% through and keeps more same-story pairs (74% vs 67%).
# Calibrated on the 2,264-chunk index, 2026-11-12.
RAG_MIN_SIM = 0.76
RAG_AUGMENT_ENABLED = False          # gates the retrieve-then-refine pass

# --- Agentic selected-story research ---
AGENTIC_RESEARCH_ENABLED = True
PARALLEL_STORY_RESEARCH = True   # research the 5 side stories side by side, and the 2 main stories side by side
AGENTIC_RESEARCH_MAX_ITERATIONS = 8   # 5 until 2026-09-25; the loop now chases open gaps, which takes rounds
AGENTIC_RESEARCH_MIN_ITERATIONS = 2
AGENTIC_RESEARCH_ADVERSARY_ENABLED = True
RAG_RESEARCH_MEMORY_ENABLED = True

# --- Intro music ---
# 'Off the Wire' (theme_song/off_the_wire/): a one-second logo, a groove that fits the host's reading and changes
# daily, a button ~4 s after the last word. Needs the Steinway sample bank below (built on a Mac, copied to the Pi,
# never committed). If it is missing or anything fails, the classic theme is used.
OFF_THE_WIRE_INTRO_ENABLED = True
OFF_THE_WIRE_BANK_PATH = "theme_song/off_the_wire/steinway_bank_48k.npz"
# The roundup's music bed, "Elsewhere" (newscaster/audio/roundup_bed.py). Its assets are built on a Mac by
# theme_song/elsewhere/build_elsewhere.py and copied to the Pi (never committed). If anything fails, the plain
# roundup is used.
ROUNDUP_BED_ENABLED = True
ROUNDUP_BED_ASSETS = "theme_song/elsewhere/elsewhere_assets.npz"

# --- Sunday opinion section (newscaster/opinion.py, 2026-10-23) ---
# Sunday mornings: one opinion piece, written by Opus, replaces the two main stories; the main picks
# join the roundup. A once-in-years story keeps the normal show. Read by Gemini TTS (Alex judged it
# "miles better" than Chirp3-HD on 2026-10-22); Chirp3-HD Schedar if Gemini fails.
OPINION_SUNDAY_ENABLED = True
OPINION_HISTORY_PATH = "stories_chosen/opinion_history.json"
# Whole-piece editor for the self-check (2026-11-09; replays in benchmarks/opinion_editor/). At extra-high
# effort Opus thinks for ~30-45k tokens, past the usual 32k output cap. About $1 a piece. Off = sentence ruling.
OPINION_EDITOR_ENABLED = True
OPINION_EDITOR_EFFORT = "xhigh"
OPINION_EDITOR_MAX_TOKENS = 96000
# Review loop (2026-11-15): a fresh Opus reviewer reads the finished piece and the writer answers its notes,
# until a reviewer finds nothing blocking. Replayed on the four aired Sundays (benchmarks/opinion_review/): a
# blind GPT-6 Astra judge preferred the new version 4 of 4 (high confidence); factual problems 15 -> 6, unnamed
# sources 11 -> 2. No piece converged: all four ran the 3 rounds (~$2.4-3.1, 11-14 min each). Off = the piece
# airs after the self-check.
OPINION_REVIEW_ENABLED = True
OPINION_REVIEW_MAX_ROUNDS = 3
OPINION_REVIEW_MAX_SECONDS = 1500
OPINION_TTS_MODEL = "gemini-3.8-flash-lite-tts"   # Gemini API only; not on the Cloud TTS API
OPINION_VOICE = "Schedar"
OPINION_FALLBACK_VOICE = "en-US-Chirp3-HD-Schedar"
OPINION_TTS_DIRECTION = ("Style: a seasoned radio essayist delivering a Sunday opinion column. Conversational, "
                         "confident, unhurried, with dry, understated wit. Let the jokes land lightly; give the "
                         "last sentence a little weight.")
OPINION_TTS_CHECK_MODEL = "gemini-3.1-flash-lite"   # transcribes each render to catch skipped or repeated words
OPINION_TTS_USD_PER_M_AUDIO_TOKENS = 6.0   # Flash-Lite TTS preview price to 2026-12-31 ($12 after); for the cost log

# --- Fact-finder auto-edit (agentic editor: fix confirmed factual errors before TTS) ---
FACT_FINDER_AUTOEDIT_ENABLED = True
FACT_FINDER_AUTOEDIT_MAX_ROUNDS = 3
# After the editor, Opus rules on each remaining flag: supported (with a quote), judgment, or a whole-sentence
# fix that must quote its evidence, or a cut (review.rule_on_flags). Catches unsupported specifics the editor
# never touches: a wrong full name, a tool no source named, an invented caveat (week of 2026-10-22).
FACT_FINDER_SOURCING_RULING_ENABLED = True

# --- Controlled source-hunter research ---
SOURCE_HUNTER_ENABLED = True
# The model researches with tools (search, open page, find in page) instead of the fixed
# search-and-filter pipeline. Blind comparison on 32 real lookups (2026-09-25): 31-1 over the
# patched source hunter, 32-0 over what aired (benchmarks/agentic_search/). Facts must carry a
# quote that code finds on a fetched page. The fixed pipeline remains the fallback on errors.
RESEARCH_TOOL_LOOP_ENABLED = True
# 2026-10-10: Claude Haiku 5.5 researches; GPT-6 Luna takes over if Haiku's calls fail.
# Blind tests on 39 fresh lookups, judged by Opus and by Codex (GPT-6 Astra), with the
# quotes-only output: both judges agreed Haiku 21 times, Luna 3 (benchmarks/haiku_vs_luna/).
RESEARCH_TOOL_PROVIDER = "anthropic"
RESEARCH_TOOL_MODEL = "claude-haiku-5-5"
RESEARCH_TOOL_FALLBACK_MODEL = "openai/gpt-6-luna"
RESEARCH_TOOL_EFFORT = "medium"
RESEARCH_TOOL_MAX_STEPS = 30
RESEARCH_TOOL_MAX_SECONDS = 300       # per lookup; then it must answer from what it has read
SOURCE_HUNTER_MAX_ITERATIONS = 3          # headline/fallback searches, on top of the question queries
SOURCE_HUNTER_QUESTION_QUERIES = True     # write short search queries from the question and search them first
SOURCE_HUNTER_MIN_QUESTION_SOURCES = 2    # stop searching question queries once this many of their pages validate
SOURCE_HUNTER_QUESTION_WINDOW_DAYS = 30   # follow-up questions search and accept pages up to this old (headline lookups: 1 and 3 days)
SOURCE_HUNTER_CANDIDATE_LIMIT = 8
SOURCE_HUNTER_NEARBY_SOURCE_LIMIT = 5
SOURCE_HUNTER_NEARBY_SOURCE_DEPTH = 4
SOURCE_HUNTER_MAX_SOURCE_CHARS = 9000

# --- Per-line loudness normalization (equalises the TTS voices before mixdown) ---
# Google's Chirp3-HD voices arrive at different levels: Chloe (Leda) measured
# ~2.5 LU below Grace (Aoede) in the same interview segment, which is audible
# when they alternate. Every synthesised line is pulled to LOUDNESS_TARGET_LUFS.
LOUDNESS_NORMALIZE_ENABLED = True
LOUDNESS_TARGET_LUFS = -23.0         # broadcast reference; the voices already sit near it
LOUDNESS_PEAK_CEILING_DB = -1.0      # a boost must never push peaks into the last dB
LOUDNESS_MAX_GAIN_DB = 12.0          # refuse to "rescue" a degenerate or near-silent render
LOUDNESS_MIN_GAIN_DB = 0.1           # below this the re-encode is not worth doing

# --- Story selection: eligibility and research robustness ---
# A Tier-2 morning where nearly every brief is UNVERIFIED is a research outage, not
# a dozen false stories (2026-07-22: 12/12 UNVERIFIED, the OpenAI/Hugging Face hack
# was judged "hypothetical"). Above this share, Tier 3 is told not to penalize it.
RESEARCH_DEGRADED_MIN_BRIEFS = 4
RESEARCH_DEGRADED_UNVERIFIED_FRACTION = 0.75
# Overlap coefficient a scraped pool line must reach against a shortlisted headline
# to be credited as that headline's source ('Reported by:' in the brief).
SOURCE_ATTRIBUTION_MIN_OVERLAP = 0.6
# A story that led becomes eligible to lead again ([DEVELOPMENT]) once this many
# days have passed since its last full segment; sooner needs a MAJOR ESCALATION.
MAIN_RECOVERY_DAYS = 2
# The repetition tagger re-emits the whole pool. If it returns fewer than this share
# of the lines, it is dropping stories, not deduplicating; retry, then merge back.
TAGGER_MIN_RETENTION = 0.7
# The tagger returns a verdict per numbered headline and code applies the tags (newscaster/tagger.py).
# False reverts to the old retype-the-pool tagger.
TAGGER_STRUCTURED = True
# 2026-09-23 test on six real mornings, each output audited alone by Opus 5.5 (serious errors):
# Luna batch 40 low 8, batch 10 low 4, medium 3, high 3; Sol batch 10 medium 1 (~$0.13/day).
TAGGER_BATCH_SIZE = 10
TAGGER_MODEL = "openai/gpt-6.1-sol"
TAGGER_REASONING_EFFORT = "medium"

# --- Headline ingestion ---
# Front pages are read with an event-first prompt (one sentence: who did what,
# when) and asked for up to this many items. The old "latest headlines" prompt let
# the model choose, and it chose about eight; that is where Navier-Stokes (09-08)
# and METR's Hugging Face findings (08-26) were lost before Tier 1 ever saw them.
SCRAPE_MAX_ITEMS = 20
# Front pages read by a real, visible Chromium on a virtual screen, then listed by the
# standard model (newscaster/scrapers/browser.py). Each falls back to the older Gemini
# scrape on any failure. Checked against Alex's own screenshots 2026-09-23.
BROWSER_SCRAPE_ENABLED = True
BROWSER_SCRAPE_SOURCES = ("npr", "ap", "dn")
BROWSER_BINARY = "chromium"
BROWSER_WAIT_SECONDS = 20
BROWSER_CONNECT_GRACE = 30   # extra seconds to keep trying the DevTools port after the wait
BROWSER_ATTEMPTS = 2         # a failed render gets one fresh browser before the Gemini fallback
BROWSER_RETRY_PAUSE = 5      # seconds between the two attempts
BROWSER_WINDOW = (1366, 3000)
BROWSER_MIN_WORDS = 300
BROWSER_TEXT_CHARS = 60000
BROWSER_SCREENSHOT_DIR = "screenshots"
BROWSER_SCREENSHOT_KEEP_DAYS = 14

# Specialist watch: AI labs and independent evaluators, read from RSS and passed
# through an event test (newscaster/scrapers/watchlist.py). Nominate-only: items
# join the pool as one more source with no special weight. Entries are (name, url)
# for RSS/Atom, or (name, url, kind); Anthropic publishes no feed, so its /news
# listing page is parsed directly (kind "anthropic-news").
WATCHLIST_ENABLED = True
WATCHLIST_LOOKBACK_HOURS = 72
# OpenAI posts many customer stories a day; at 8, the GPT-6 Sol and Luna launch
# (Sep 22, 2026) was pushed out of the window by next-day case studies.
WATCHLIST_MAX_ITEMS_PER_FEED = 25
WATCHLIST_FEEDS = [
    ('OpenAI', 'https://openai.com/news/rss.xml'),
    ('Anthropic', 'https://www.anthropic.com/news', 'anthropic-news'),
    ('Google DeepMind', 'https://deepmind.google/blog/rss.xml'),
    ('METR', 'https://metr.org/feed.xml'),
    ('AI Incident Database', 'https://incidentdatabase.ai/rss.xml'),
    ('Import AI', 'https://importai.substack.com/feed'),
]

# Beat feeds: business, science and technology, health, courts, world. Each entry is
# (group, [(outlet, url), ...]) with an optional third item: one extra instruction
# for that group's selection prompt. Front pages
# never carried Navier-Stokes (Quanta, Science, CNBC did) and the pool had no
# markets, health or courts source at all. Each beat is read from RSS with a 24h
# window, and one heavy-model call picks up to BEAT_MAX_ITEMS concrete events, so
# roughly 160 feed items a day become about 40 pool lines. Probed 2026-09-15:
# MarketWatch, Lawfare, Reuters, Science.org and Nature feeds were dead or empty.
BEATS_ENABLED = True
BEAT_LOOKBACK_HOURS = 24
BEAT_MAX_ITEMS = 8
# Topic-group picks moved from Opus to GPT-6 Luna at high effort (2026-10-02, about $0.25/day saved).
# On the groups whose 04:00 input could be rebuilt, Luna kept 22/24 of Opus's picks and Opus
# rerun kept 23/24; Opus triage re-scores everything these picks pass on. Luna at medium effort
# produced runaway 1,000+ line replies in the triage test, so stay at high.
BEAT_MODEL = "openai/gpt-6-luna"
BEAT_REASONING_EFFORT = "high"
BEAT_MAX_ITEMS_PER_FEED = 30
BEAT_FEEDS = [
    ('Business and markets', [
        ('CNBC', 'https://www.cnbc.com/id/100003114/device/rss/rss.html'),
        ('CNBC Business', 'https://www.cnbc.com/id/10001147/device/rss/rss.html'),
    ]),
    ('Science and technology', [
        ('Quanta Magazine', 'https://www.quantamagazine.org/feed/'),
        ('Ars Technica', 'https://feeds.arstechnica.com/arstechnica/index'),
    ]),
    ('Health', [
        ('STAT News', 'https://www.statnews.com/feed/'),
        ('KFF Health News', 'https://kffhealthnews.org/feed/'),
    ]),
    ('Courts', [
        ('SCOTUSblog', 'https://www.scotusblog.com/feed/'),
    ]),
    ('World', [
        ('BBC World', 'http://feeds.bbci.co.uk/news/world/rss.xml'),
        ('Al Jazeera', 'https://www.aljazeera.com/xml/rss/all.xml'),
        ('The Guardian World', 'https://www.theguardian.com/world/rss'),
    ]),
    # Added 2026-09-23 after probing ~35 feeds from the Pi. Local: Alex moved to
    # Temecula and commutes to La Jolla; the Union-Tribune feed is 403 and the
    # Press-Enterprise feed is gone. AI press: Meta, xAI, Mistral and DeepSeek publish
    # no feeds, so the lab watch cannot see them (it missed Meta Connect 2026).
    # Official records: the primary documents behind stories AP reports second-hand.
    ('San Diego and Temecula', [
        ('KPBS', 'https://www.kpbs.org/index.rss'),
        ('Times of San Diego', 'https://timesofsandiego.com/feed/'),
        ('Voice of San Diego', 'https://voiceofsandiego.org/feed/'),
        ('Valley News', 'https://myvalleynews.com/feed/'),
        ('City of Temecula', 'https://temeculaca.gov/RSSFeed.aspx?ModID=1&CID=All-newsflash.xml'),
    ], "Choose only local events: things that happened in San Diego County, Riverside County or Temecula, "
       "or California state actions aimed at them. Skip national and world stories even when a local outlet "
       "carries them; other sources cover those."),
    ('AI and tech press', [
        ('The Verge AI', 'https://www.theverge.com/rss/ai-artificial-intelligence/index.xml'),
        ('Simon Willison', 'https://simonwillison.net/atom/everything/'),
        ('404 Media', 'https://www.404media.co/rss/'),
        ('Hacker News (300+ points)', 'https://hnrss.org/frontpage?points=300'),
    ]),
    ('Official records', [
        ('Federal Register (presidential documents)',
         'https://www.federalregister.gov/api/v1/documents.rss?conditions%5Btype%5D%5B%5D=PRESDOCU'),
        ('FDA press releases', 'https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/press-releases/rss.xml'),
    ]),
]


def init():
    """Load API keys from keys.txt. Must be called before using any key constants."""
    global KEYS, GOOGLE_GENAI_API_KEY, ANTHROPIC_API_KEY, OPENROUTER_API_KEY
    global GOOGLE_SEARCH_API_KEY, OPENWEATHERMAP_API_KEY, GOOGLE_CSE_ID, TINYFISH_API_KEY
    KEYS = load_keys()
    GOOGLE_GENAI_API_KEY = require_key(KEYS, "google_genai_api")
    ANTHROPIC_API_KEY = require_key(KEYS, "anthropic_api")
    OPENROUTER_API_KEY = require_key(KEYS, "openrouter_api")
    GOOGLE_SEARCH_API_KEY = require_key(KEYS, "google_search_api")
    OPENWEATHERMAP_API_KEY = require_key(KEYS, "openweathermap_api")
    GOOGLE_CSE_ID = require_key(KEYS, "google_cse_id")
    TINYFISH_API_KEY = KEYS.get("tinyfish_api") or None   # optional; needed only when SEARCH_PROVIDER is "tinyfish"
