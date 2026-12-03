"""Can the repetition tagger run cheaper? Replays real tagger calls from the Pi's LLM audit log on other
settings and counts, per headline, how often each one gives the same verdict and arc as GPT-6.1 Sol.

Sol is run twice so its agreement with itself gives the noise floor. Agreement is not correctness:
read the disagreements (written to the output file) before switching anything.

    python3 -m benchmarks.tier_swap.run_tagger_agree <audit dir> <out.jsonl> [runs] [setting ...]
"""
import collections
import concurrent.futures
import glob
import hashlib
import json
import re
import sys

from benchmarks.tier_swap.run_tier_swap import call

SOL, TERRA = "openai/gpt-6.1-sol", "openai/gpt-6.1-terra"
SETTINGS = {              # model, effort, cap the "Audience knows" text?
    "sol_a": (SOL, "medium", False), "sol_b": (SOL, "medium", False),
    "terra": (TERRA, "medium", False), "terra_high": (TERRA, "high", False),
    "sol_cap": (SOL, "medium", True), "terra_cap": (TERRA, "medium", True),
}


def cap_listing(system, head=300, tail=300):
    """Keep the first and last characters of each arc's 'Audience knows' text."""
    def cap(m):
        text = m.group(2)
        if len(text) <= head + tail + 20:
            return m.group(0)
        return m.group(1) + text[:head].rsplit(" ", 1)[0] + " ... " + text[-tail:].split(" ", 1)[-1]
    return re.sub(r"(\| Audience knows: )(.*?)(?=\n\[ARC: |\n\nFor each headline)", cap, system, flags=re.S)


def logged_runs(audit_dir):
    runs = collections.OrderedDict()
    for path in sorted(glob.glob(audit_dir + "/llm_audit.jsonl*")):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "Tagger" in str(r.get("name")) and r.get("event") == "success":
                key = r["timestamp"][:13] + "_" + hashlib.md5(r["system_prompt"].encode()).hexdigest()[:6]
                runs.setdefault(key, {"system": r["system_prompt"], "batches": []})
                if r["user_prompt"] not in runs[key]["batches"]:
                    runs[key]["batches"].append(r["user_prompt"])
    return collections.OrderedDict(sorted(runs.items()))


def replay(job):
    from newscaster.tagger import parse_decisions
    setting, key, run = job
    model, effort, capped = SETTINGS[setting]
    system = cap_listing(run["system"]) if capped else run["system"]
    slugs = set(re.findall(r"\[ARC:\s*([^\]\s]+)\s*\]", system))
    spec = {"provider": "openrouter", "model": model, "name": model, "reasoning": effort}
    rows, cost = [], 0.0
    for user in run["batches"]:
        heads = dict(re.findall(r"^(\d+)\. (.*)$", user, flags=re.M))
        try:
            text, _secs, usage = call(spec, user, system)
            decisions, _problems = parse_decisions(text, {int(n) for n in heads}, slugs, True)
            cost += usage.get("cost") or 0
        except Exception as e:           # a failed batch counts as no decision, as in production
            decisions = {}
            print(setting, key, "batch failed:", type(e).__name__, str(e)[:120])
        for n, headline in heads.items():
            verdict, arc = decisions.get(int(n), ("undecided", None))
            rows.append({"n": int(n), "headline": headline, "verdict": verdict, "arc": arc})
    return {"setting": setting, "run": key, "system_chars": len(system), "cost": round(cost, 4), "rows": rows}


def main():
    import newscaster.config as config
    config.init()
    config.LLM_AUDIT_LOG_ENABLED = False
    audit_dir, out = sys.argv[1], sys.argv[2]
    n_runs = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    names = sys.argv[4:] or ["sol_a", "sol_b", "terra", "sol_cap", "terra_cap"]
    runs = list(logged_runs(audit_dir).items())[-n_runs:]
    jobs = [(name, key, run) for name in names for key, run in runs]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for result in pool.map(replay, jobs):
            open(out, "a").write(json.dumps(result, ensure_ascii=False) + "\n")
            print(result["setting"], result["run"], "headlines", len(result["rows"]), "cost", result["cost"], flush=True)


if __name__ == "__main__":
    main()
