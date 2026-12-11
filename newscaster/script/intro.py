import re
from newscaster import edition
from newscaster.llm import get_llm_response, call_with_default
from newscaster.logging import print_and_write
from newscaster.prompts import TITLE_PROMPT, INTRO_PROMPT_TEMPLATE, weather_example


def greeting(formatted_date, which=None):
    if edition.is_evening(which):
        return "Good evening Alex and friends. I'm Grace. Today is {}, and this is the evening edition of Alex's News.".format(formatted_date)
    return "Good Morning Alex and friends. I'm Grace. Today is {}, and you're listening to Alex's News.".format(formatted_date)


def intro_writer(formatted_date, weather_string, topics, formatted_date2, stories):
    """topics and stories are dicts keyed by slot. Failed slots are absent."""
    headlines_by_slot = {}
    episode_title_parts = []
    for slot, story in stories.items():
        title = get_llm_response(story, system_prompt=TITLE_PROMPT, mode="standard")

        retry_count = 0
        while len(title) > 80 and retry_count < 5:
            title = get_llm_response(story, system_prompt=TITLE_PROMPT, mode="standard")
            retry_count += 1

        episode_title_parts.append(title)
        headlines_by_slot[slot] = title

    episode_title = ', '.join(episode_title_parts)
    print_and_write('episode_title', episode_title)
    outfile = open('episode_titles/{}.txt'.format(formatted_date2), 'w', encoding='utf-8')
    outfile.write(episode_title)
    outfile.close()

    intro1 = greeting(formatted_date)
    intro_prompt = INTRO_PROMPT_TEMPLATE.format(
        intro1=intro1,
        date=formatted_date,
        weather=weather_string,
        weather_example=weather_example(),
    )

    headline_string = '\n'.join(headlines_by_slot[slot] for slot in sorted(headlines_by_slot)) + '\n'

    intro2 = _narrate(f"On the program today, we have several stories. Stay with us. {headline_string}",
                      headline_string, intro_prompt)
    return intro1, intro2


def opinion_intro(formatted_date, weather_string, piece):
    """An opinion Sunday's intro: Grace's greeting and weather, then the opinion piece and the roundup.
    piece is opinion.write_opinion()'s {"title", "teaser"}, or None if the writer failed."""
    intro1 = greeting(formatted_date)
    intro_prompt = INTRO_PROMPT_TEMPLATE.format(
        intro1=intro1, date=formatted_date, weather=weather_string, weather_example=weather_example())
    if piece:
        lineup = f"Our Sunday opinion section: {piece['teaser']}\nThen the rest of the news in our roundup.\n"
    else:
        lineup = "This Sunday, the latest headlines in our roundup.\n"
    intro2 = _narrate(f"On the program today: {lineup}", lineup, intro_prompt)
    return intro1, intro2


# Grace has just greeted; a second greeting aired as "Good evening, I mean, let's get started" (11-18 pm,
# 12-03 pm) and "Good evening, but we already had that covered" (12-10 pm).
_GREETS = re.compile(r"^\W*(good (morning|evening|afternoon|day)|hello|hi|welcome)\b", re.I)


def _narrate(default, user_prompt, intro_prompt, attempts=3):
    """The weather-and-lineup line, rewritten if it opens with a greeting (the last try is kept if all do)."""
    for _ in range(attempts):
        text = call_with_default(default, user_prompt, system_prompt=intro_prompt, _log_label='intro2-narration')
        if not _GREETS.match(text):
            return text
        print_and_write(f"Intro line opened with a greeting; rewriting: {text[:80]!r}")
    return text
