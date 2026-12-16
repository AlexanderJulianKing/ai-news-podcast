"""Google bills Chirp 3 HD voices only past the first million characters each month (pricing page, 2026-12-16)."""
import json

from newscaster import costs


def test_chirp_characters_within_the_free_million_cost_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWSCASTER_LOG_DIR", str(tmp_path))
    earlier = [("2026_11_30", 900_000), ("2026_12_01", 600_000), ("2026_12_02_pm", 390_000)]
    with open(tmp_path / "run_costs.jsonl", "w", encoding="utf-8") as f:
        for key, chars in earlier:
            f.write(json.dumps({"key": key, "by_item": {"tts: Chirp3-HD": {"units": chars}}}) + "\n")
    costs.reset()
    costs.record("tts", "Chirp3-HD", 30_000 * 30e-6, units=30_000, unit="chars")
    costs.record("llm", "Opus", 1.00)
    total = costs.write_run_summary("2026_12_03")
    # 990,000 December characters came before this run, so 20,000 of its 30,000 are past the free million.
    row = json.loads((tmp_path / "run_costs.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["by_item"]["tts: Chirp3-HD"]["usd"] == 0.6
    assert row["by_category"]["tts"] == 0.6 and total == 1.6
