"""Tests for arc-identity recovery: joining a chosen (possibly rephrased,
de-tagged) headline back to the slug the dedup tagger assigned it.

Background: the dedup tagger reliably prepends [UPDATE: slug] / [MAJOR ESCALATION:
slug] to recurring headlines, but the Tier-3 selection prompts strip that prefix,
so find_matching_arc() (which only parses the prefix) never recovers the slug and
every story spawns a fresh single-episode arc. These helpers rebuild the
{clean headline -> (tag, slug)} association from the tagger's own output and
recover it for a chosen headline, so arcs accumulate episodes again.
"""

from datetime import date

from newscaster.dedup import build_headline_arc_map, format_arcs_for_dedup, recover_arc_for_headline


# A realistic slice of dedup-tagger output (June 27 production): some lines carry
# slugs, some are plain section headers / untagged new stories.
TAGGED_TEXT = """NPR:
[MAJOR ESCALATION: hormuz_strait_tensions] US strikes Iran in response to a drone attack on a ship.
[UPDATE: fed_chair_inflation] Inflation hits 3-year high, official says.
[UPDATE: ukraine_russia_strikes] Ukraine unleashes one of its heaviest drone bombardments of Russia.
[UPDATE: scotus_immigration_ruling] Experts Warn of Population Decline Following SCOTUS Immigration Ruling
A Trump commission urges 'bridges' between church and state in sweeping draft report
The Associated Press:
"""


def test_dedup_arc_context_includes_recent_main_coverage():
    today = date.today().strftime("%Y_%m_%d")
    ledger = {
        "arcs": {
            "us_iran_escalation": {
                "last_covered": today,
                "topic": "Ongoing U.S.-Iran conflict",
                "audience_state": "The countries are already exchanging strikes.",
                "episodes": [
                    {"date": "2026_07_10", "coverage": "main", "headline": "First exchange"},
                    {"date": "2026_07_11", "coverage": "side", "headline": "Diplomatic reaction"},
                    {"date": "2026_07_12", "coverage": "main", "headline": "Second exchange"},
                    {"date": "2026_07_13", "coverage": "main", "headline": "Third exchange"},
                ],
            }
        }
    }

    context = format_arcs_for_dedup(ledger)

    assert "Recent main coverage:" in context
    assert "2026_07_10: First exchange" in context
    assert "2026_07_12: Second exchange" in context
    assert "2026_07_13: Third exchange" in context
    assert "Diplomatic reaction" not in context


def test_build_map_keeps_only_tagged_lines():
    m = build_headline_arc_map(TAGGED_TEXT)
    # Four tagged lines -> four entries; untagged headline and section headers excluded.
    assert len(m) == 4
    assert ("MAJOR ESCALATION", "hormuz_strait_tensions") in m.values()
    assert ("UPDATE", "fed_chair_inflation") in m.values()


def test_build_map_handles_empty_or_untagged_text():
    assert build_headline_arc_map("") == {}
    assert build_headline_arc_map("Just a plain headline\nAnother one") == {}


def test_recover_exact_match_modulo_case_and_punctuation():
    m = build_headline_arc_map(TAGGED_TEXT)
    # The overview picker echoed this headline without the trailing period.
    assert recover_arc_for_headline(
        "Inflation hits 3-year high, official says", m
    ) == ("UPDATE", "fed_chair_inflation")
    # Case differences must not defeat the match.
    assert recover_arc_for_headline(
        "experts warn of population decline following scotus immigration ruling", m
    ) == ("UPDATE", "scotus_immigration_ruling")


def test_recover_verbatim_main_pick():
    m = build_headline_arc_map(TAGGED_TEXT)
    assert recover_arc_for_headline(
        "US strikes Iran in response to a drone attack on a ship.", m
    ) == ("MAJOR ESCALATION", "hormuz_strait_tensions")


def test_recover_clear_subset_rephrase():
    m = build_headline_arc_map(TAGGED_TEXT)
    # A shortened rephrase that is clearly the same story (all words a subset).
    assert recover_arc_for_headline(
        "Ukraine unleashes heaviest drone bombardments of Russia", m
    ) == ("UPDATE", "ukraine_russia_strikes")


def test_recover_returns_none_for_unrelated_headline():
    m = build_headline_arc_map(TAGGED_TEXT)
    assert recover_arc_for_headline(
        "Local school board approves new cafeteria menu", m
    ) is None


def test_recover_returns_none_for_heavy_paraphrase():
    # Documents the known limitation: a heavily reworded headline for the same
    # real-world event degrades to "no match" (a fresh arc), which is no worse
    # than today's behavior — never a WRONG match (which would inject the wrong
    # audience_state).
    m = build_headline_arc_map(
        "[UPDATE: venezuela_earthquake_aftermath] Venezuelans take search for the "
        "missing into their own hands as earthquake death toll climbs\n"
    )
    assert recover_arc_for_headline(
        "Thousands still missing in Venezuela following magnitude 7.2 earthquake", m
    ) is None


def test_recover_with_empty_map_is_none():
    assert recover_arc_for_headline("anything", {}) is None


# --- Real production tagger output: Gemma wraps tags in markdown (bullets,
# headings, bold, numbers), so the tag is NEVER at the literal start of a line.
# These lines are copied from the 2026-06-28 llm audit log.
REAL_GEMMA_OUTPUT = """Here are the de-duplicated headlines:

NPR:
*   **[MAJOR ESCALATION: us_iran_strikes_4] Conflict in the Middle East:** US airstrikes again hit Iran as Tehran strikes Bahrain and Kuwait, further imperiling the interim deal.
*   **[UPDATE: europe_heat_wave_2] Climate & Weather:** Central Europe sizzles as heat records are smashed in Switzerland, Denmark, and the Czech Republic.
*   **FIFA World Cup:** Egypt advances past the group stage after a 1-1 draw with Iran.
*   **[UPDATE: inflation_record_high] Economy:** A key inflation gauge surges to a 3-year high, and mortgage rates continue to climb.

The Associated Press:
### **2. [UPDATE: venezuela_earthquake_2] Desperate Search for Survivors in Venezuela**
"""


def test_build_map_parses_markdown_wrapped_tags():
    m = build_headline_arc_map(REAL_GEMMA_OUTPUT)
    # Four tagged lines; the untagged FIFA bullet and section headers excluded.
    assert ("MAJOR ESCALATION", "us_iran_strikes_4") in m.values()
    assert ("UPDATE", "europe_heat_wave_2") in m.values()
    assert ("UPDATE", "inflation_record_high") in m.values()
    assert ("UPDATE", "venezuela_earthquake_2") in m.values()
    assert len(m) == 4


def test_recover_real_main_pick_from_markdown_output():
    # The exact 2026-06-28 lead headline the picker chose, de-tagged.
    m = build_headline_arc_map(REAL_GEMMA_OUTPUT)
    chosen = ("Conflict in the Middle East: US airstrikes again hit Iran as Tehran "
              "strikes Bahrain and Kuwait, further imperiling the interim deal.")
    assert recover_arc_for_headline(chosen, m) == ("MAJOR ESCALATION", "us_iran_strikes_4")


def test_untagged_markdown_headline_is_not_swallowed_into_neighbor():
    # The untagged FIFA bullet sits between two tagged lines; it must NOT be folded
    # into the europe_heat_wave_2 key, and an Egypt/FIFA headline must not match it.
    m = build_headline_arc_map(REAL_GEMMA_OUTPUT)
    assert recover_arc_for_headline("Egypt advances past the group stage at the World Cup", m) is None


def test_build_map_splits_multiple_tags_on_one_line():
    # Gemma sometimes crams several tagged items onto one line (semicolon-joined).
    one_line = (
        "World roundup: [UPDATE: alpha_story] Alpha vote passes the House; "
        "[MAJOR ESCALATION: bravo_story] Bravo conflict erupts into open war"
    )
    m = build_headline_arc_map(one_line)
    assert recover_arc_for_headline("Alpha vote passes the House", m) == ("UPDATE", "alpha_story")
    assert recover_arc_for_headline("Bravo conflict erupts into open war", m) == ("MAJOR ESCALATION", "bravo_story")


# --- SIDE-COVERED: the third tag type (coverage depth) ------------------------

def test_build_map_reads_side_covered_tags_alongside_the_others():
    text = (
        "[SIDE-COVERED: ai_safety_cyberattacks] Trump downplays AI regulation\n"
        "[UPDATE: fed_chair_inflation] Inflation hits 3-year high\n"
    )
    m = build_headline_arc_map(text)
    assert m["trump downplays ai regulation"] == ("SIDE-COVERED", "ai_safety_cyberattacks")
    assert m["inflation hits 3 year high"] == ("UPDATE", "fed_chair_inflation")


def test_recover_side_covered_pick_after_tier3_strips_the_tag():
    m = build_headline_arc_map("* **[SIDE-COVERED: ai_safety_cyberattacks]** Trump downplays AI regulation\n")
    assert recover_arc_for_headline("Trump downplays AI regulation", m) == ("SIDE-COVERED", "ai_safety_cyberattacks")


def test_the_tagger_sees_each_story_topic_in_brief():
    # 2026-11-15: topics held whole research write-ups (up to 5,500 characters); the tagger's arc log was
    # ~108k tokens, about $0.46 a run. Topics cut to 300 characters agreed with full ones on 98.0% of 711
    # verdicts (two full runs: 98.7%).
    from datetime import date
    ledger = {"arcs": {"ukraine_war": {"topic": "FINDINGS: " + "Zelenskyy met allies in Kyiv. " * 200,
                                       "last_covered": date.today().strftime("%Y_%m_%d"),
                                       "audience_state": "knows about the drone strikes"}}}
    context = format_arcs_for_dedup(ledger)
    topic = context.split("Topic: ", 1)[1].split(" | Last covered:", 1)[0]
    assert len(topic) <= 303 and topic.startswith("FINDINGS: Zelenskyy met allies")
    assert "knows about the drone strikes" in context            # what the audience knows stays whole


def test_tagger_still_sees_a_story_that_led_three_weeks_ago():
    """2026-12-02: the SNAP rule led on Nov 10 pm, then led again as a "new" story, because the tagger's
    list only held arcs covered in the last 14 days. Arcs live 45 days; a story that LED stays listed."""
    from datetime import timedelta
    day = lambda n: (date.today() - timedelta(days=n)).strftime("%Y_%m_%d")
    ledger = {"arcs": {
        "usda_food_aid_cuts": {
            "last_covered": day(22) + "_pm", "topic": "USDA proposes narrowing SNAP categorical eligibility",
            "audience_state": "LONG AUDIENCE STATE " * 50,
            "episodes": [{"date": day(22) + "_pm", "coverage": "main", "headline": "A proposed SNAP rule could cut food aid"}]},
        "old_side_story": {
            "last_covered": day(22), "topic": "A roundup item", "audience_state": "x",
            "episodes": [{"date": day(22), "coverage": "side", "headline": "Roundup item"}]},
        "fresh_side_story": {
            "last_covered": day(3), "topic": "A recent roundup item", "audience_state": "what listeners heard",
            "episodes": [{"date": day(3), "coverage": "side", "headline": "Recent item"}]},
    }}

    lines = {line.split("]")[0][6:]: line for line in format_arcs_for_dedup(ledger).split("\n")}

    assert set(lines) == {"usda_food_aid_cuts", "fresh_side_story"}
    assert "A proposed SNAP rule could cut food aid" in lines["usda_food_aid_cuts"]
    assert "LONG AUDIENCE STATE" not in lines["usda_food_aid_cuts"]     # older arcs get the short form
    assert "what listeners heard" in lines["fresh_side_story"]
