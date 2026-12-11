"""Grace greets in the first intro line; the second must not greet again or talk about having greeted."""
from unittest.mock import patch

from newscaster.script import intro


def test_a_second_greeting_is_rewritten(monkeypatch):
    # 2026-12-10 pm aired "Good evening, but we already had that covered, so let's get right to the weather."
    replies = iter(["Good evening, but we already had that covered, so let's get right to the weather. Temecula is 70.",
                    "For the drive home, Temecula is about seventy this evening."])
    with patch("newscaster.llm.safe.get_llm_response", side_effect=lambda *a, **k: next(replies)):
        _intro1, intro2 = intro.opinion_intro("Thursday, December tenth", "Temecula is 70.", None)
    assert intro2 == "For the drive home, Temecula is about seventy this evening."
