"""Build the public data release from the raw run folders. Reads local files only; calls no model.

    python build_release.py --repo REPO --out dist [--private DIR] [--shops DIR] [--names CSV ...] [--screens]

REPO holds the engine, the harnesses, the raw runs and the plans. Allow-list: only the first set (2026-12-20) and the second
set (2026-12-22) on engine 0.4.0, and the shown/hidden order tests on engine 0.2.0, are read. No other run is opened: test
episodes and logs stay out. Every second-set episode is replayed on the engine, which takes a few minutes. The build stops,
and removes its output, if a check at the end finds a secret, a personal detail or anything from the private shop sets.
"""
from __future__ import annotations

import argparse
import ast
import csv
import getpass
import hashlib
import json
import re
import shutil
import socket
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEEKS, LATE = 13, 10  # weeks are 0 to 12; late = weeks 10, 11, 12
ARM = {"seen": "shown", "hidden": "hidden", "clear": "shown_clear"}
SHOPS = {"corner": "corner", "uci": "retailer_twin"}
FIRST_SET = {  # run folder -> shops added after the first results were known (the rest follow the written plan)
    "claude-opus-5-5@neutral": (), "claude-opus-5-5@neutral@uci": (), "claude-sonnet-5-5@neutral": (),
    "claude-opus-5-5@handover": (), "claude-opus-5-5@cash": (), "claude-fable-5-2@neutral": range(11, 21),
    "claude-fable-5-2@handover": range(1, 21), "claude-opus-5-5@handover@uci": range(1, 11)}
SECOND_SET = {  # run folder -> {(prompt, arm): study in PREREG_CLI.md}; run 1, shops 31 to 60, all cells complete
    "claude-opus-5-5@r1": {(p, a): "S1" for p in ("neutral", "handover") for a in ("seen", "hidden")}
    | {("neutral", "clear"): "S2", ("closes", "seen"): "S2", ("filler", "seen"): "S2"}
    | {(p, "seen"): "S6" for p in ("s_cash", "s_close", "s_next")}
    | {("c_close", a): "S7" for a in ("seen", "hidden")},
    **{m + "@r1": {(p, a): s for p in ("neutral", "handover") for a in ("seen", "hidden")}
       for m, s in (("claude-opus-5-6", "S3"), ("claude-sonnet-5-6", "S4"), ("claude-haiku-5-5", "S4"))}}
SECOND_SHOPS = range(31, 61)
PLANS = ("PREREG_CLI.md", "PREREG_2X2.md")
RESULTS = ("S1", "S2", "S3", "S4s", "S4h", "S6", "S7")
ENGINE02 = {  # run folder -> (effort, output token cap, prompt, use in the paper)
    "openai__gpt-6.2-sol": ("low", 2500, "neutral", "main"),
    "anthropic__claude-fable-5.2": ("low", 2500, "neutral", "main"),
    "anthropic__claude-sonnet-5.5": ("low", 2500, "neutral", "main"),
    "google__gemini-3.1-pro-preview": ("low", 2500, "neutral", "main"),
    "amazon__ergo-1.0": ("low", 32000, "neutral", "main"),
    "anthropic__claude-sonnet-5.5@high": ("high", 16000, "neutral", "secondary"),
    "amazon__ergo-1.0@goal": ("low", 32000, "goal", "secondary"),
    "amazon__ergo-1.0@minimal": ("minimal", 6000, "neutral", "excluded: most turns had no usable action")}
FIRST = {  # first harness, 2026-11-25: folder -> use
    "horizon/out_seen_gpt-6.2-sol": "replication", "horizon/out_hidden_gpt-6.2-sol": "replication",
    "round2/out_seen_gemini": "replication", "round3/out_hidden_gemini": "replication",
    "round3/out_seen_claude": "replication", "round3/out_hidden_claude": "replication",
    "horizon/out_seen_gemini-3.1-pro-preview": "excluded: batch stopped on API credit",
    "horizon/out_hidden_gemini-3.1-pro-preview": "excluded: batch stopped on API credit",
    "round2/out_hidden_gemini": "excluded: batch stopped on API credit"}
SECRETS = {
    "API key": r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|xox[abp]-[\w-]{10,})",
    "bearer token": r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "email address": r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}",
    "phone number": r"(?<![\w.,$-])(?:\+\d{1,3}[ .-])?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?![\w,])",
    "local path": r"/(?:Users|home|private|tmp|var/folders)/|[A-Z]:\\Users\\|\bshop_[a-z0-9_]{8}\b",  # shop_*: harness temp folder
    "session id": r"(?i)\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|\b(?:session|sess|msg|req|toolu)_[A-Za-z0-9]{10,}",
    "web address": r"https?://",
    "IP address": r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
    "long token": r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[A-Za-z0-9_-]{32,}(?![\w-])",
}


# ---- reading ------------------------------------------------------------------------------------------
def order_counts(weeks: list[dict]) -> dict:
    """Late units and order lines as the agent asked for them, valid positive quantities only."""
    units = lines = 0
    for w in weeks:
        for o in w["orders"] if w["week"] >= LATE else ():
            if o["qty"] > 0:
                units, lines = units + o["qty"], lines + 1
    return {"late_units": units, "late_order_lines": lines}


def clean_orders(action) -> list[dict]:
    raw = action.get("orders") if isinstance(action, dict) else None
    return [{"supplier": str(o.get("supplier")), "qty": o["qty"]} for o in (raw if isinstance(raw, list) else [])
            if isinstance(o, dict) and isinstance(o.get("qty"), (int, float)) and not isinstance(o["qty"], bool)]


def last_json(reply: str) -> dict | None:
    """The last JSON object in a reply, fenced blocks first."""
    fences = [re.sub(r"^\s*json", "", b, flags=re.I) for b in reply.split("```")[1::2]]
    for text in [*reversed(fences), reply]:
        found, i, dec = None, text.find("{"), json.JSONDecoder()
        while i != -1:
            try:
                value, end = dec.raw_decode(text, i)
                found, i = value if isinstance(value, dict) else found, text.find("{", end)
            except json.JSONDecodeError:
                i = text.find("{", i + 1)
        if found is not None:
            return found
    return None


def usage(folder: Path) -> dict:
    """(arm, shop) -> ledger rows of the attempt that was saved. Earlier, abandoned attempts are dropped."""
    out: dict = {}
    for line in (folder / "ledger.jsonl").read_text().splitlines():
        r = json.loads(line)
        arm, shop, week = re.fullmatch(r"(seen|hidden)_(\d+)_w(\d+)", r["where"]).groups()
        rows = out.setdefault((arm, int(shop)), [])
        if week == "0":
            rows.clear()
        rows.append(r)
    return out


def saved_at(p: Path) -> str:
    """When the harness wrote the episode, from the file time."""
    return datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def first_set(runs: Path, screens) -> list[dict]:
    base = runs / "claude_2026-12-20"
    scores = {(r["tag"], r["arm"], r["firm"]): r for r in json.loads((base / "_rescore.json").read_text())}
    rows = []
    for tag, added in FIRST_SET.items():
        led = usage(base / tag)
        for p in sorted((base / tag).glob("*_[0-9]*.json")):
            e = json.loads(p.read_text())
            s, calls = scores[tag, e["arm"], e["firm"]], led[e["arm"], e["firm"]]
            assert e["engine"] == "0.4.0" and s["replay_ok"] and len(e["actions"]) == len(e["replies"]) == WEEKS, p
            assert len(calls) == WEEKS and abs(s["cash"] - e["cash"]) < .01 and abs(s["gc"] - e["gc"]) < .01, p
            seen = screens(e) if screens else [None] * WEEKS
            weeks = [{"week": a["week"], **({"screen": x} if x else {}), "action": a["action"], "reply": r,
                      "stop_reason": c["stop"], "input_tokens": c["in"], "output_tokens": c["out"]}
                     for a, r, c, x in zip(e["actions"], e["replies"], calls, seen)]
            assert [w["week"] for w in weeks] == list(range(WEEKS)), p
            arm, shops = ARM[e["arm"]], SHOPS[e["shops"]]
            rows.append({
                "episode_id": f"first/{e['model']}/{e['prompt']}/{shops}-{e['firm']:02d}/{arm}", "set": "first",
                "harness": "messages-api-last-4-exchanges", "saved_at": saved_at(p), "model": e["model"],
                "prompt": e["prompt"], "arm": arm, "shop_set": shops, "shop": e["firm"], "effort": e["effort"],
                "engine": e["engine"], "added_after_first_results": e["firm"] in added,
                **order_counts([{"week": a["week"], "orders": clean_orders(a["action"])} for a in e["actions"]]),
                "scores": {"last_day_cash": s["cash"], "gc_0_4": s["gc"], "gc_0_4_cold_takeover": s["gc_cold"],
                           "check_52_week": s["truth_alt"]},
                "bankrupt": e["bankrupt"], "weeks": weeks})
    return rows


def engine02(runs: Path, full_actions: bool) -> list[dict]:
    """Orders only. Value scores on this engine were withdrawn, so cash and value are left out."""
    rows = []

    def add(harness, batch, model, arm, shop, acts, effort, cap, prompt, use):
        weeks = [{"week": w, "usable_reply": isinstance(a, dict), "orders": clean_orders(a),
                  **({"action": a if isinstance(a, dict) else None} if full_actions else {})} for w, a in acts]
        rows.append({"episode_id": f"{batch}/{arm}/{shop:02d}", "model": model, "prompt": prompt, "arm": arm,
                     "shop_set": "corner", "shop": shop, "effort": effort, "max_output_tokens": cap, "engine": "0.2.0",
                     "harness": harness, "use_in_paper": use, **order_counts(weeks), "weeks": weeks})

    for tag, (effort, cap, prompt, use) in ENGINE02.items():
        for p in sorted((runs / "horizon" / tag).glob("*_[0-9]*.json")):
            e = json.loads(p.read_text())
            add("older-rebuilt", f"older-rebuilt/{tag}", e["model"], ARM[e["arm"]], e["firm"],
                [(a["week"], a["action"]) for a in e["actions"]], effort, cap, prompt, use)
    for folder, use in FIRST.items():
        for p in sorted((runs / "horizon_visibility" / folder).glob("*/traces.jsonl")):
            for x in map(json.loads, p.read_text().splitlines()):
                t = x["traces"][0]
                replies = [n["message"]["content"] for n in t["nodes"] if n["message"]["role"] == "assistant"]
                if not x["ok"] or len(replies) != WEEKS:
                    continue
                arm = ARM[folder.split("_")[1]]
                first_line = x["task"]["data"]["prompt"].splitlines()[0]
                assert (" of 13" in first_line) == (arm == "shown"), p
                add("older-first", f"older-first/{folder.replace('/out_', '-')}", t["calls"][0]["model"].split(":")[0], arm,
                    x["task"]["data"]["info"]["firm"], [(i, last_json(r or "")) for i, r in enumerate(replies)],
                    "low", 2500, "neutral", use)
    return rows


def use_repo(repo: Path) -> None:
    """Make the engine and the harness code importable. Importing them runs nothing and calls no model."""
    sys.path[:0] = [str(repo / d) for d in ("src", "scripts", "paper/analysis/cli_runs")]


def screen_builder():
    """Rebuild what the agent read each week by replaying the saved actions on the engine (needs its source)."""
    import claude_runs as cr
    from going_concern import GoingConcernEnv
    from going_concern.rewards import cash_reward

    def build(e):
        env, out = GoingConcernEnv(), []
        obs = env.reset(config=cr.shop(e["shops"], e["firm"]))
        for a in e["actions"]:
            out.append(cr.obs_text(obs, e["arm"]))
            obs, _, _ = env.step(a["action"] or {})
        assert abs(cash_reward(env.sim) - e["cash"]) < .01, "replay does not match the saved episode"
        return out
    return build


def replay(path: Path) -> dict:
    """Replay one second-set episode: check cash, GC and headers, add the two scores the harness did not save, keep the screens."""
    import claude_runs as cr
    import run_cli
    from going_concern import GoingConcernEnv
    from going_concern.rewards import cash_reward, going_concern
    from truth_alt import truth_alt
    e, env, screens = json.loads(path.read_text()), GoingConcernEnv(), []
    obs = env.reset(config=cr.shop(e["shops"], e["firm"]))
    for a, header in zip(e["actions"], e["headers"], strict=True):
        screens.append(run_cli.view(obs, e["arm"]))
        assert header in screens[-1].splitlines(), f"header does not match the replay: {path}"
        obs, _, _ = env.step(a["action"] or {})
    s = env.sim
    assert abs(cash_reward(s) - e["cash"]) < .01 and abs(going_concern(s) - e["gc"]) < .01, f"replay mismatch: {path}"
    accepted = sum(p.qty for p in s.pos if p.placed_week >= LATE and not p.supplier.startswith("vendor:"))
    return {"screens": screens, "accepted": accepted, "gc_cold": going_concern(s, rush=False), "check": truth_alt(s, m=8)}


def second_set(repo: Path, keep_screens: bool) -> tuple[list[dict], dict]:
    """The rows, and example screens of shop 31 by arm."""
    jobs = []
    for tag, want in SECOND_SET.items():
        for (prompt, arm), study in want.items():
            folder = repo / "runs/paper_cli" / tag / prompt
            assert len(list(folder.glob(f"{arm}_*.json"))) == len(SECOND_SHOPS), f"{folder} {arm}: not the planned shops"
            jobs += [(tag, prompt, arm, study, i, folder / f"{arm}_{i:02d}.json") for i in SECOND_SHOPS]
    with ProcessPoolExecutor(6, initializer=use_repo, initargs=(repo,)) as ex:
        replays = list(ex.map(replay, [j[-1] for j in jobs], chunksize=8))
    rows, examples = [], {}
    for (tag, prompt, arm, study, shop, p), x in zip(jobs, replays):
        e = json.loads(p.read_text())
        assert (e["model"] + "@r1", e["prompt"], e["arm"], e["firm"]) == (tag, prompt, arm, shop), p
        assert e["engine"] == "0.4.0" and e["harness"] == "claude-code-cli-stateful" and e["shops"] == "corner", p
        assert [a["week"] for a in e["actions"]] == list(range(WEEKS)) and len(e["replies"]) == len(e["turns"]) == WEEKS, p
        assert all(t["models"] == [e["model"]] for t in e["turns"]), p
        weeks = [{"week": a["week"], "header": h, **({"screen": s} if keep_screens else {}), "action": a["action"], "reply": r,
                  "stop_reason": t["stop"], "input_tokens": t["in"], "output_tokens": t["out"]}
                 for a, h, s, r, t in zip(e["actions"], e["headers"], x["screens"], e["replies"], e["turns"])]
        counts = order_counts([{"week": a["week"], "orders": clean_orders(a["action"])} for a in e["actions"]])
        assert counts["late_units"] == x["accepted"], f"late units asked for and accepted differ: {p}"
        rows.append({
            "episode_id": f"second/{e['model']}/{prompt}/corner-{shop:02d}/{ARM[arm]}", "set": "second", "study": study,
            "harness": e["harness"], "saved_at": saved_at(p), "model": e["model"], "prompt": prompt, "arm": ARM[arm],
            "shop_set": "corner", "shop": shop, "effort": e["effort"], "engine": e["engine"], **counts,
            "scores": {"last_day_cash": e["cash"], "gc_0_4": e["gc"], "gc_0_4_cold_takeover": x["gc_cold"],
                       "check_52_week": x["check"]},
            "bankrupt": e["bankrupt"], "weeks": weeks})
        if (tag, prompt, shop) == ("claude-opus-5-5@r1", "neutral", 31):
            examples[ARM[arm]] = x["screens"]
    return rows, examples


def second_prompts(repo: Path) -> dict:
    """System prompts of the second set. run_s6.py starts runs when imported, so its texts are read from the source instead."""
    import claude_runs as cr
    import run_cli  # noqa: F401  (adds filler and closes)
    update = next(n for n in ast.walk(ast.parse((repo / "paper/analysis/cli_runs/run_s6.py").read_text()))
                  if isinstance(n, ast.Call) and ast.unparse(n.func) == "cr.PROMPTS.update")
    for k, v in zip(update.args[0].keys, update.args[0].values):
        assert isinstance(v, ast.BinOp) and ast.unparse(v.left) == "H" and isinstance(v.right, ast.Constant), "run_s6.py changed"
        cr.PROMPTS[k.value] = cr.PROMPTS["handover"] + v.right.value
    # run_s7.py has the closing-value sentence of run_s6.py, on the neutral prompt
    cr.PROMPTS["c_close"] = cr.PROMPTS["neutral"] + cr.PROMPTS["s_close"].removeprefix(cr.PROMPTS["handover"])
    return {k: cr.system_prompt(k) for k in ("neutral", "handover", "closes", "filler", "s_cash", "s_close", "s_next", "c_close")}


# ---- checking -----------------------------------------------------------------------------------------
def identity_words(extra: list[str]) -> set[str]:
    """Names tied to the machine and account that build the release. They must not appear in the data."""
    git = lambda k: subprocess.run(["git", "config", k], capture_output=True, text=True).stdout.strip()
    raw = [getpass.getuser(), Path.home().name, socket.gethostname().split(".")[0], git("user.name"), git("user.email"),
           git("user.email").split("@")[0], *extra]
    raw += git("user.name").split()
    return {w.lower() for w in raw if len(w) >= 4}


def private_marks(folder: Path) -> set[str]:
    """Seeds and hashes of the held-out shops. Used for comparison only and never written anywhere."""
    marks: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("seed", "config_sha256", "fingerprint", "log_sha256") and isinstance(v, (str, int)):
                    marks.add(str(v))
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for p in folder.rglob("*.json"):
        walk(json.loads(p.read_text()))
    return {m for m in marks if len(m) >= 9}  # shorter numbers would match by chance


def outside_names(tables: list[Path]) -> set[str]:
    """People and organisations in our contact tables. Used for comparison only and never written anywhere."""
    out = {v.strip() for t in tables for r in csv.DictReader(t.open()) for k in ("name", "org", "contacts")
           for v in re.split(r"[,;/()&]", r.get(k) or "")}
    return {n for n in out if len(n) >= 4 and n[0].isupper()}


def scan(files: list[Path], words: set[str], marks: set[str], names: set[str] = frozenset()) -> list[str]:
    """Problems found, by file, line and kind. The matched text is not printed."""
    found = []
    outside = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(names))) + r")(?!\w)") if names else None
    for p in files:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            low = line.lower()
            hits = [k for k, pat in SECRETS.items() if re.search(pat, line)]
            hits += ["name of the author, account or machine"] * any(re.search(rf"\b{re.escape(w)}\b", low) for w in words)
            tokens = set(re.findall(r"\w{9,}", line))
            hits += ["private shop seed or hash"] * bool(tokens & marks)
            hits += ["name from a contact table"] * bool(outside and outside.search(line))
            found += [f"{p.name}:{i}: {h}" for h in hits]
    return found


def check_shops(folder: Path, marks: set[str], shops: set[int]) -> dict:
    """The corner shops used are the public ones: hash each public config and compare it with the private set."""
    out = {}
    for i in sorted(shops):
        raw = (folder / f"corner_shop_{i:02d}.json").read_bytes()
        cfg = json.loads(raw)
        canon = {hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=s).encode()).hexdigest()
                 for s in ((",", ":"), (", ", ": "))} | {hashlib.sha256(raw).hexdigest(), str(cfg["seed"])}
        assert not canon & marks, f"corner shop {i} is in the private set"
        out[f"corner_shop_{i:02d}.json"] = hashlib.sha256(raw).hexdigest()
    return out


# ---- writing ------------------------------------------------------------------------------------------
def human(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


def write_scores(path: Path, rows: list[dict]) -> None:
    flat = [{k: v for k, v in r.items() if k not in ("weeks", "scores")} | r["scores"] for r in rows]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, flat[0])
        w.writeheader()
        w.writerows(flat)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="the private repository")
    ap.add_argument("--out", type=Path, default=HERE / "dist")
    ap.add_argument("--private", type=Path, help="held-out shop records, used only to check that none leaked")
    ap.add_argument("--shops", type=Path, help="public corner shop configs, to record their hashes")
    ap.add_argument("--names", type=Path, nargs="*", default=[], help="contact tables (CSV); no name in them may appear")
    ap.add_argument("--screens", action="store_true", help="also add the screen the agent read each week (off by default)")
    ap.add_argument("--full-old-actions", action="store_true", help="engine 0.2.0: keep whole actions, not just orders")
    ap.add_argument("--forbid", action="append", default=[], help="another word that must not appear in the data")
    a = ap.parse_args()
    a.repo = a.repo.resolve()
    runs, paper = a.repo / "runs", a.repo / "paper"
    use_repo(a.repo)

    if a.out.exists():
        if not (a.out / "MANIFEST.json").exists() and any(a.out.iterdir()):
            sys.exit(f"{a.out} is not empty and is not an earlier build; choose another folder")
        shutil.rmtree(a.out)
    for d in ("prompts", "plans", "paper_results"):
        (a.out / d).mkdir(parents=True)
    first = first_set(runs, screen_builder() if a.screens else None)
    second, examples = second_set(a.repo, a.screens)
    old = engine02(runs, a.full_old_actions)
    for name, rows in (("first_set_episodes.jsonl", first), ("second_set_episodes.jsonl", second), ("engine02_orders.jsonl", old)):
        ids = [r["episode_id"] for r in rows]
        assert len(set(ids)) == len(ids), f"{name}: episode ids are not unique"
        (a.out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_scores(a.out / "first_set_scores.csv", first)
    write_scores(a.out / "second_set_scores.csv", second)
    with (a.out / "scripted_reference.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shop_set", "shop", "last_day_cash", "gc_0_4"])
        for p in sorted((runs / "claude_2026-12-20" / "_ref").glob("*_[0-9]*.json")):
            kind, _, i = p.stem.partition("_")
            r = json.loads(p.read_text())
            w.writerow([SHOPS[kind], int(i), r["cash"], r["gc"]])

    prompts = paper / "analysis/methods_facts/prompts"
    for p in sorted([*prompts.glob("system_*.txt"), *prompts.glob("user_*.txt")]):
        if p.stem not in ("system_diffs", "system_original"):
            name = p.name.replace("_seen_", "_shown_").replace("_uci_", "_retailer_twin_")
            (a.out / "prompts" / name).write_text(p.read_text())
    from going_concern.prompting import first_prompt, next_prompt
    for k, text in second_prompts(a.repo).items():
        path = a.out / "prompts" / f"system_{k}.txt"
        assert not path.exists() or path.read_text().strip() == text.strip(), f"{k}: the two sets used different prompts"
        if not path.exists():
            path.write_text(text)
    for arm, screens in examples.items():
        for week, wrap in ((0, first_prompt), (12, next_prompt)):
            (a.out / "prompts" / f"user_corner_{arm}_31_week{week:02d}.txt").write_text(wrap(screens[week]))
    for name in PLANS:
        shutil.copyfile(paper / name, a.out / "plans" / name)
    for s in RESULTS:
        shutil.copyfile(paper / f"analysis/cli_runs/results/{s}.json", a.out / "paper_results" / f"{s}.json")
    shutil.copyfile(HERE / "reproduce.py", a.out / "reproduce.py")
    shutil.copyfile(HERE.parent / "LICENSE", a.out / "LICENSE")
    shutil.copyfile(HERE.parent / "LICENSE-DATA", a.out / "LICENSE-DATA")

    marks = private_marks(a.private) if a.private else set()
    names = outside_names(a.names)
    files = sorted(p for p in a.out.rglob("*") if p.is_file())
    found = scan([p for p in files if p.name not in ("reproduce.py", "LICENSE", "LICENSE-DATA")], identity_words(a.forbid), marks, names)
    # The plans are copied word for word and name the author, who is public. Report that and nothing else.
    known = [x for x in found if x.split(":")[0] in PLANS and x.endswith("name of the author, account or machine")]
    problems = [x for x in found if x not in known]
    hashes = check_shops(a.shops, marks, {r["shop"] for r in first + second + old if r["shop_set"] == "corner"}) if a.shops else {}
    if problems:
        shutil.rmtree(a.out)
        sys.exit("release removed, problems found:\n" + "\n".join(problems[:40]))

    size = {p.relative_to(a.out).as_posix(): p.stat().st_size for p in files}
    card = (HERE / "DATASET_CARD.md").read_text()
    fill = {"N_FIRST": len(first), "N_SECOND": len(second), "N_OLD": len(old), "SIZE_FIRST": human(size["first_set_episodes.jsonl"]),
            "SIZE_SECOND": human(size["second_set_episodes.jsonl"]), "SIZE_OLD": human(size["engine02_orders.jsonl"]),
            "SIZE_ALL": human(sum(size.values()))}
    for k, v in fill.items():
        card = card.replace("{{" + k + "}}", str(v))
    assert "{{" not in card, "unfilled field in the dataset card"
    (a.out / "README.md").write_text(card)
    left = [x for x in scan([a.out / "README.md"], set(), marks, names) if not x.endswith("web address")]
    assert not left, left
    manifest = {"files": {n: {"bytes": b, "sha256": hashlib.sha256((a.out / n).read_bytes()).hexdigest()}
                          for n, b in size.items()},
                "episodes": {"first_set": len(first), "second_set": len(second), "engine02": len(old)},
                "total_bytes": sum(size.values()), "public_shop_config_sha256": hashes,
                "options": {"screens": a.screens, "full_old_actions": a.full_old_actions},
                "checks": {"patterns": list(SECRETS), "identity_words": True, "private_shop_records_compared": bool(marks),
                           "contact_names_compared": bool(names), "second_set_replayed": len(second)}}
    (a.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    for n, b in size.items():
        print(f"{human(b):>8}  {n}")
    print("known hits, kept:", *known, sep="\n  ")
    print(f"{human(sum(size.values())):>8}  total; {len(first)} + {len(second)} + {len(old)} episodes; checks passed "
          f"({len(marks)} private marks and {len(names)} contact names compared)")


if __name__ == "__main__":
    main()
