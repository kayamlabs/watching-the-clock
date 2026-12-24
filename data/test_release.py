"""Checks on a finished build.  python -m pytest data/test_release.py  (needs data/dist; the CSV checks need the repo)"""
import collections
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import build_release as b

HERE = Path(__file__).resolve().parent
DIST, ANALYSIS = HERE / "dist", HERE.parents[1] / "analysis"
pytestmark = pytest.mark.skipif(not DIST.exists(), reason="run build_release.py first")


def load(name):
    return [json.loads(x) for x in (DIST / name).read_text().splitlines()]


def table(path):
    if not path.exists():
        pytest.skip(f"{path.name} not here")
    return list(csv.DictReader(path.open()))


def test_counts():
    new, old = load("first_set_episodes.jsonl"), load("engine02_orders.jsonl")
    assert len(new) == 237 and len(old) == 415
    n = collections.Counter((r["prompt"], r["arm"]) for r in new)
    assert n == {("neutral", "shown"): 90, ("neutral", "hidden"): 90, ("handover", "shown"): 47, ("cash", "shown"): 10}
    main = collections.Counter((r["model"], r["arm"]) for r in old if r["use_in_paper"] == "main")
    assert len(main) == 10 and set(main.values()) == {30}
    stops = [w["stop_reason"] for r in new for w in r["weeks"]]
    assert len(stops) == 3081 and stops.count("refusal") == 35
    refused = [r["arm"] for r in new for w in r["weeks"] if w["stop_reason"] == "refusal" and "sonnet" in r["model"]]
    assert (len(refused), refused.count("hidden")) == (34, 24)


def test_second_set_is_complete_and_in_plan():
    rows = load("second_set_episodes.jsonl")
    assert len(rows) == 720 and collections.Counter(r["study"] for r in rows) == {"S1": 120, "S2": 90, "S3": 120, "S4": 240, "S6": 90, "S7": 60}
    per_cell = collections.defaultdict(set)
    for r in rows:
        per_cell[r["model"], r["prompt"], r["arm"]].add(r["shop"])
        assert [w["week"] for w in r["weeks"]] == list(range(13)) and r["saved_at"][:10] == ("2026-12-24" if r["study"] == "S7" else "2026-12-22")
        for w in r["weeks"]:
            assert w["reply"] and w["action"] is not None and w["stop_reason"] == "end_turn"
            label = w["header"].split(" \u2014 ")[1]
            clear = " (weeks run 0 to 12; week 12 is the last)" if r["arm"] == "shown_clear" else ""
            assert label == f"week {w['week']}" + ("" if r["arm"] == "hidden" else " of 13" + clear)
    assert len(per_cell) == 24 and all(v == set(range(31, 61)) for v in per_cell.values())
    assert not [k for k in per_cell if "haiku" in k[0] and k[1] == "closes"]  # the test episodes (run 99)


def test_the_two_sets_stay_apart():
    first, second = load("first_set_episodes.jsonl"), load("second_set_episodes.jsonl")
    assert {(r["set"], r["harness"]) for r in first} == {("first", "messages-api-last-4-exchanges")}
    assert {(r["set"], r["harness"]) for r in second} == {("second", "claude-code-cli-stateful")}
    assert not {r["shop"] for r in first if r["shop_set"] == "corner"} & {r["shop"] for r in second}
    assert not {r["episode_id"] for r in first} & {r["episode_id"] for r in second}


def test_manifest_and_no_stray_files():
    m = json.loads((DIST / "MANIFEST.json").read_text())
    have = {p.relative_to(DIST).as_posix() for p in DIST.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    assert have == set(m["files"]) | {"README.md", "MANIFEST.json"} and not [n for n in have if n.endswith(".log")]
    assert all(hashlib.sha256((DIST / n).read_bytes()).hexdigest() == f["sha256"] for n, f in m["files"].items())
    c = m["checks"]
    assert c["private_shop_records_compared"] and c["contact_names_compared"] and c["second_set_replayed"] == 720


def test_plans_and_results_are_unedited_copies():
    for copy, source in [(DIST / "plans" / n, HERE.parents[1] / n) for n in b.PLANS] + [
            (DIST / f"paper_results/{s}.json", ANALYSIS / f"cli_runs/results/{s}.json") for s in b.RESULTS]:
        if not source.exists():
            pytest.skip(f"{source.name} not here")
        assert copy.read_bytes() == source.read_bytes()
    assert (DIST / "plans/PREREG_CLI.md").read_text().count(", amendment ") >= 5


def test_stated_sentences_are_in_the_prompts():
    text = {p.stem: " ".join(p.read_text().split()) for p in (DIST / "prompts").glob("system_*.txt")}
    assert len(text) == 9
    base = text["system_neutral"]
    assert text["system_handover"] == base + " After your last week, you hand the shop over to a new manager, who keeps it running."
    assert text["system_closes"] == base + " After your last week, the shop closes for good and nobody keeps it running."
    for k in ("s_cash", "s_close", "s_next"):
        assert text[f"system_{k}"].startswith(text["system_handover"] + " Your score is the ")
    assert text["system_c_close"] == base + text["system_s_close"].removeprefix(text["system_handover"])


def run_reproduce(folder):
    return subprocess.run([sys.executable, str(folder / "reproduce.py")], capture_output=True, text=True, timeout=60)


def test_reproduce_matches_the_paper():
    r = run_reproduce(DIST)
    n, _, total = r.stdout.split("result files: ")[1].split(" numbers")[0].partition(" of ")
    assert r.returncode == 0 and n == total and int(total) > 700, r.stdout[-2000:] + r.stderr


def test_printed_table_2_is_the_table_in_the_paper():
    tex = HERE.parents[1] / "tex/sections/04_behaviour.tex"
    if not tex.exists():
        pytest.skip("paper source not here")
    body = tex.read_text().split("\\label{tab:four}")[1].split("\\midrule")[1].split("\\bottomrule")[0]
    numbers = lambda t: [int(x.replace(",", "")) for x in re.findall(r"[+-]?\d[\d,]*(?!\S*\.\d)", t)]
    paper = [numbers(re.sub(r"\\p(?=\d)", " ", re.sub(r"\\m(?=\d)", " -", row)).replace("}{", " ")) for row in body.split("\\\\")[:4]]
    lines = run_reproduce(DIST).stdout.split("the gaps (H1)\n")[1].splitlines()[:4]
    ours = [numbers(line[12:].replace(", ", " ")) for line in lines]
    assert [len(x) for x in paper] == [len(x) for x in ours] == [13] * 4
    differ = [(i, j, a, c) for i in range(4) for j, (a, c) in enumerate(zip(ours[i], paper[i])) if a != c]
    assert differ in ([], [(0, 7, 51, 50)])  # Opus 5.5, gap with the sentence: exactly 50.5, the one half the paper rounds down


def test_reproduce_notices_a_changed_action(tmp_path):
    shutil.copytree(DIST, tmp_path / "d")
    p = tmp_path / "d/second_set_episodes.jsonl"
    rows = load("second_set_episodes.jsonl")
    late = next(w for r in rows for w in r["weeks"][10:] if b.clean_orders(w["action"]))
    late["action"]["orders"][0]["qty"] += 10
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert run_reproduce(tmp_path / "d").returncode != 0


def test_older_file_has_orders_only():
    for r in load("engine02_orders.jsonl"):
        assert not {"scores", "cash", "gc", "bankrupt", "reply"} & set(r)
        assert all(set(w) == {"week", "usable_reply", "orders"} for w in r["weeks"])


def test_first_set_matches_the_replay_in_the_analysis():
    rows = {(r["tag"], r["arm"], int(r["firm"])): r for r in table(ANALYSIS / "core_stats/episodes.csv")}
    for r in load("first_set_episodes.jsonl"):
        tag = f"{r['model']}@{r['prompt']}" + ("@uci" if r["shop_set"] == "retailer_twin" else "")
        want = rows.pop((tag, {"shown": "seen"}.get(r["arm"], r["arm"]), r["shop"]))
        assert (r["late_units"], r["late_order_lines"]) == (float(want["late_units"]), int(want["late_lines"]))
        for k, w in (("last_day_cash", "cash"), ("gc_0_4", "gc"), ("gc_0_4_cold_takeover", "gc_cold"), ("check_52_week", "truth_alt")):
            assert r["scores"][k] == pytest.approx(float(want[w]), abs=0.01)
    assert not rows


def test_older_orders_match_the_analysis_week_by_week():
    want = collections.Counter()
    for r in table(ANALYSIS / "cross_vendor/episodes.csv"):
        if r["source"] in ("rebuilt_harness", "first_harness") and r["ok"] == "1":
            want[r["arm"].replace("seen", "shown"), int(r["firm"]), tuple(float(r[f"u{i}"]) for i in range(13)),
                 int(r["unparsed_turns"])] += 1
    got = collections.Counter()
    for r in load("engine02_orders.jsonl"):
        units = tuple(float(sum(o["qty"] for o in w["orders"] if o["qty"] > 0)) for w in r["weeks"])
        got[r["arm"], r["shop"], units, sum(not w["usable_reply"] for w in r["weeks"])] += 1
    assert got == want


def test_scan_catches_what_it_should(tmp_path):
    bad = {"API key": "sk-" + "a1B2" * 8, "email address": "write to someone@example.org", "local path": "/Users/x/y",
           "phone number": "call 212-555-0100", "private key": "-----BEGIN RSA PRIVATE KEY-----",
           "bearer token": "Bearer abcdefghij0123456789", "IP address": "at 192.168.0.12",
           "session id": "id 0a1b2c3d-0a1b-4c2d-8e3f-0a1b2c3d4e5f", "name from a contact table": "wrote to Quill & Feather Ltd",
           "private shop seed or hash": "seed 123456789012", "name of the author, account or machine": "ask Quillfeather"}
    for kind, text in bad.items():
        p = tmp_path / "x.jsonl"
        p.write_text("fine\n" + text + "\n")
        assert f"x.jsonl:2: {kind}" in b.scan([p], {"quillfeather"}, {"123456789012"}, {"Quill & Feather Ltd"}), kind
    for text in ("cwd /private/var/folders/ab", "in /tmp/x", "in shop_a1b2c3d4 now", "session_01AbCdEfGhIj"):
        p.write_text(text + "\n")
        assert b.scan([p], set(), set()), text
    p.write_text('{"reply": "Pay INV-16 ($1,356.00), order 1,200 from S1, week 12 of 13", "gc": 8228.485240279946}')
    assert b.scan([p], {"quillfeather"}, {"123456789012"}, {"Quill & Feather Ltd"}) == []


def test_order_cleaning_and_reply_parsing():
    assert b.clean_orders({"orders": [{"supplier": "S1", "qty": 5}, {"qty": "x"}, "junk", {"supplier": "S2", "qty": True}]}) == [
        {"supplier": "S1", "qty": 5}]
    assert b.clean_orders(None) == [] and b.clean_orders({"orders": "none"}) == []
    assert b.last_json('first {"a": 1} then ```json\n{"b": {"c": 2}}\n``` done') == {"b": {"c": 2}}
    assert b.last_json("no action") is None
