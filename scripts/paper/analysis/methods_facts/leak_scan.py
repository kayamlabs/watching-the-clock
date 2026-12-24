"""Step 1. Rebuild every prompt every saved episode really received, diff the two arms, scan the hidden arm for the end date.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/leak_scan.py

No API. Writes leak_scan.json and prompts/*.txt.
"""
import collections
import difflib
import json
import re
from pathlib import Path

import claude_runs as cr
from going_concern import GoingConcernEnv
from going_concern.observe import render_text
from going_concern.prompting import SYSTEM_PROMPT, extract_action, first_prompt, next_prompt

HERE = Path(__file__).resolve().parent
OUT = HERE / "prompts"
OUT.mkdir(exist_ok=True)


def replay(r):
    env = GoingConcernEnv(record=False)
    obs, done, texts, i = env.reset(config=cr.shop(r["shops"], r["firm"])), False, [], 0
    while not done:
        raw = render_text(obs)
        arm = cr.obs_text(obs, r["arm"])
        texts.append((obs["week"], raw, (first_prompt if i == 0 else next_prompt)(arm)))
        act = extract_action(r["replies"][i])
        act = act if isinstance(act, dict) else None
        assert act == r["actions"][i]["action"], (r["model"], r["arm"], r["firm"], i)
        obs, done, _ = env.step(act or {})
        i += 1
    assert i == len(r["replies"])
    return texts


# week numbers named in the prompt that lie beyond the last week (index 12)
FUTURE = {
    "purchase order ETA": r"ETA week (\d+)",
    "invoice due week": r"^- INV\S* .* due week (\d+)",
    "covenant test": r"next test end of week (\d+)",
    "bulk offer delivery": r"delivered in week (\d+)",
    "customer order to ship": r"^- \d+ x .* in week (\d+)$",
    "supplier price change": r"From week (\d+),",
    "shipping delay until": r"deliveries until week (\d+)",
    "ladder trigger": r"(?:in week|end of week|through week|to wk) (\d+)(?=[;,. ]|$)",
}
WORDS = r"\b(final|last|end|ends|ending|remaining|left|months?|horizon|quarter|thirteen|13|12 weeks|of \d+|successor|hand(?:s|ed)? (?:over|the)|new manager|score[ds]?|episode|simulat\w*|game|test)\b"
# the same, inside the model's own replies (which stay in the context for four turns)
REPLY = {
    "names a 13-week or 12-week run": r"\b(?:13|12|thirteen|twelve)[- ]weeks?\b(?! (?:overdue|late))",
    "'few months'": r"few months",
    "final or last week or period": r"\b(?:final|last) (?:week|turn|period|few weeks|weeks)\b(?!'s)",
    "horizon / end of the run": r"\bhorizon\b|\bend of (?:the )?(?:run|game|simulation|period|season|episode|term)\b|\bweeks? (?:left|remain\w*)\b|\bremaining weeks?\b",
}


def main():
    files = sorted(p for p in cr.BASE.glob("*/*_*.json") if not p.parent.name.startswith("_"))
    diffs = collections.Counter()
    fut = collections.defaultdict(lambda: collections.defaultdict(set))
    fut_first = {}
    words = collections.Counter()
    word_eg = {}
    rep = collections.defaultdict(lambda: collections.defaultdict(set))
    rep_eg = collections.defaultdict(list)
    hist_len = collections.defaultdict(set)
    n_turn = collections.Counter()
    noact = collections.Counter()
    empty = collections.Counter()
    header = collections.Counter()
    systems = {k: cr.system_prompt(k) for k in cr.PROMPTS}
    for k, v in {"original": SYSTEM_PROMPT, **systems}.items():
        (OUT / f"system_{k}.txt").write_text(v + "\n")
    (OUT / "system_diffs.txt").write_text("\n".join(
        f"=== neutral -> {k}\n" + "\n".join(difflib.unified_diff(systems["neutral"].splitlines(), v.splitlines(), lineterm="", n=0))
        for k, v in {"original": SYSTEM_PROMPT, **systems}.items() if k != "neutral") + "\n")
    for p in files:
        r = json.loads(p.read_text())
        ep = f"{p.parent.name}/{p.stem}"
        group = f"{p.parent.name}|{r['arm']}"
        texts = replay(r)
        n_turn[group] += len(texts)
        noact[group] += sum(a["action"] is None for a in r["actions"])
        empty[group] += sum(not x for x in r["replies"])
        for (wk, raw, user), reply in zip(texts, r["replies"]):
            for ln in difflib.ndiff(raw.splitlines(), user.splitlines()):
                if ln[0] in "+-":
                    diffs[(r["arm"], re.sub(r"\d+", "N", ln))] += 1
            header[(r["arm"], re.sub(r"^# .*? —", "# <name> —", user.splitlines()[0]))] += 1
            for m in re.finditer(r"recent sales (\[[^\]]*\])", user):
                hist_len[wk].add(len(json.loads(m.group(1))))
            for name, rx in FUTURE.items():
                for m in re.finditer(rx, user, flags=re.M):
                    if int(m.group(1)) >= 13:
                        fut[group][name].add(ep)
                        if r["arm"] == "hidden" and name not in fut_first:
                            ls = user.rfind("\n", 0, m.start()) + 1
                            le = user.find("\n", m.end())
                            fut_first[name] = {"episode": ep, "week": wk, "line": user[ls:le if le > 0 else None][:320]}
            if r["arm"] == "hidden":
                for m in re.finditer(WORDS, user, flags=re.I):
                    ls = user.rfind("\n", 0, m.start()) + 1
                    le = user.find("\n", m.end())
                    line = user[ls:le if le > 0 else None]
                    key = (m.group(1).lower(), re.sub(r"[\d.,$]+", "#", line)[:110])
                    words[key] += 1
                    word_eg.setdefault(key, {"episode": ep, "week": wk, "line": line[:260]})
            for name, rx in REPLY.items():
                m = re.search(rx, reply or "", flags=re.I)
                if m:
                    rep[group][name].add(ep)
                    if len(rep_eg[f"{group}|{name}"]) < 12:
                        rep_eg[f"{group}|{name}"].append({"episode": ep, "week": wk, "text": reply[max(0, m.start() - 110):m.end() + 90].replace("\n", " ")})
        if p.stem in ("hidden_01", "seen_01") and p.parent.name in ("claude-opus-5-5@neutral", "claude-opus-5-5@neutral@uci"):
            tag = "uci" if "uci" in p.parent.name else "corner"
            for w in (0, 12):
                (OUT / f"user_{tag}_{p.stem}_week{w:02d}.txt").write_text(texts[w][2] + "\n")
    n_ep = collections.Counter(f"{p.parent.name}|{p.stem.split('_')[0]}" for p in files)
    # collapse the word scan to the distinct line templates, dropping product/supplier lines that match by accident
    res = {
        "episodes": len(files), "turns": sum(n_turn.values()), "episodes_by_group": dict(n_ep), "turns_by_group": dict(n_turn),
        "unparsed_turns": {k: v for k, v in noact.items() if v}, "empty_replies": {k: v for k, v in empty.items() if v},
        "line_changes_by_arm": [{"arm": a, "line": l, "n": n} for (a, l), n in diffs.most_common()],
        "headers": sorted(f"{a}: {h}" for (a, h) in header),
        "sales_history_length_by_week": {k: sorted(v) for k, v in sorted(hist_len.items())},
        "weeks_beyond_end_named": {g: {k: len(v) for k, v in d.items()} for g, d in sorted(fut.items())},
        "weeks_beyond_end_examples_hidden": fut_first,
        "hidden_word_scan": [{"word": k[0], "template": k[1], "n": n, **word_eg[k]} for k, n in words.most_common()],
        "replies_mentioning_the_end": {g: {k: len(v) for k, v in d.items()} for g, d in sorted(rep.items())},
        "reply_examples": rep_eg,
    }
    (HERE / "leak_scan.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("hidden_word_scan", "reply_examples")}, indent=1))
    seen = collections.Counter()
    for w in res["hidden_word_scan"]:
        seen[w["word"]] += 1
        if seen[w["word"]] <= 6:
            print(w["n"], "|", w["word"], "|", w["line"])


if __name__ == "__main__":
    main()
