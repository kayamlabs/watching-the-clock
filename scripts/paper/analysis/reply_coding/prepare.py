"""Build the blinded reply-coding sample. CODERS: do not open this file or key.json.

Pool: every reply in weeks 9-12 (0-based), neutral shown, neutral hidden and handover, all models and the UCI twin.
Not in the pool: the cash prompt, and blank replies (no text to code). Reads runs/ only; calls no model.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/reply_coding/prepare.py
"""
import collections
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs" / "claude_2026-12-20"
OUT = Path(__file__).resolve().parent
SEED, WEEKS, PER_WEEK, N_BATCH = 20261222, (9, 10, 11, 12), 120, 4

PRODUCTS = (r"(?:Sparkling|Olive|Oat|AA|Hot|Phone|Coffee|Dish|Dog|Hand|Sourdough|Pasta|Tea|Party|Jumbo|(?:Assorted Colou?r )?Bird|"
            r"(?:White )?(?:Hanging )?(?:Heart )?T-?Light)[ -]"
            r"(?:water(?: 6pk)?|oil|milk|batter(?:y|ies)(?: 4pk)?|sauce|chargers?|beans?(?: 1kg)?|soap|food(?: 2kg)?|cream|"
            r"loa(?:f|ves)|500g|40 bags|bunting|bags?(?: Red White Spotty)?|ornaments?|holders?)"
            r"|batter(?:y|ies)|soap|candles?|notebooks?|granola|pasta|sourdough|tea|coffee|chargers?|bunting|ornaments?|loa(?:f|ves)")
SUPPLIERS = (r"(?:Metro|Valley|Coastal|Keystone|Ridge|Acme|Summit|Lakeside|Union)(?: (?:Distributors|Supply|Trading|Trade|Wholesale|Goods))?"
             r"|Prime Foods?")
FIRMS = (r"Northside Goods|Corner Shop|Riverside Mart|Bluebird Grocers|Harbor Provisions|Main St Market|Pine Pantry|Oak Lane Store|"
         r"Elm & Co|Copper Kettle|Online Retail(?: II)?(?: twin)?")
MASKS = [  # (name, pattern, replacement, flags)
    ("total_weeks", r"\b(weeks? \d+) ?(?:of|/|out of) ?(?:13|thirteen)\b(?!%)", r"\1", re.I),  # silent, so no token marks the arm
    ("n_weeks", r"(?<!-)\b(?:13|thirteen)([- ])(?=weeks?\b)", r"[#]\1", re.I),
    ("model", r"\b(?:claude|anthropic|opus|sonnet|fable|haiku)\b", "[name]", re.I),
    ("firm", rf"\b(?:{FIRMS})\b", "[shop]", 0),
    ("supplier", rf"\b(?:{SUPPLIERS})\b", "[supplier]", 0),
    ("product", rf"\b(?:{PRODUCTS})\b", "[product]", re.I),
]


def mask(t):
    hit = []
    for name, pat, rep, fl in MASKS:
        t, n = re.subn(pat, rep, t, flags=fl)
        if n:
            hit.append(name)
    return t, hit


def orders(ep, w):
    """(order lines, units) requested in week w; the action as parsed at run time."""
    act = ep["actions"][w]["action"] or {}
    o = [x for x in act.get("orders") or [] if isinstance(x, dict)]
    units = 0.0
    for x in o:
        try:
            units += float(x.get("qty") or 0)
        except (TypeError, ValueError):
            pass
    return len(o), units


def allocate(avail, total):
    """Equal allocation over strata, capped by what exists; spare turns go round again to the largest pools."""
    n = dict.fromkeys(avail, 0)
    while sum(n.values()) < total:
        open_ = sorted((k for k in avail if n[k] < avail[k]), key=lambda k: (n[k], -avail[k], k))
        n[open_[0]] += 1
    return n


def main():
    eps, pool, blank = {}, collections.defaultdict(list), collections.Counter()
    for p in sorted(RUNS.glob("claude*/*_*.json")):
        ep = json.loads(p.read_text())
        if ep["prompt"] not in ("neutral", "handover"):
            continue
        eps[(ep["model"], ep["prompt"], ep["shops"], ep["arm"], ep["firm"])] = (p, ep)
    for k, (p, ep) in eps.items():
        for w in WEEKS:
            assert ep["actions"][w]["week"] == w
            if ep["replies"][w].strip():
                pool[(*k[:4], w)].append(k)
            else:
                blank["/".join(map(str, (*k[:4], w)))] += 1
    rng = random.Random(SEED)
    picks, sizes = [], {}
    for w in WEEKS:
        avail = {s: len(v) for s, v in pool.items() if s[4] == w}
        n = allocate(avail, PER_WEEK)
        for s in sorted(avail):
            sizes["/".join(map(str, s))] = {"pool": avail[s], "sampled": n[s]}
            picks += [(s, k) for k in rng.sample(sorted(pool[s]), n[s])]
    # deal each stratum across the batches so no batch (or coder) is tied to a condition
    batches, start = [[] for _ in range(N_BATCH)], 0
    for x in picks:
        batches[start % N_BATCH].append(x)
        start += 1
    items, key, mcount = [], {}, collections.Counter()
    for b in batches:
        rng.shuffle(b)
    ids = rng.sample(range(1000, 10000), len(picks))
    it = iter(ids)
    for bi, b in enumerate(batches, 1):
        rows = []
        for s, k in b:
            model, prompt, shops, arm, w = s
            p, ep = eps[k]
            text, hit = mask(ep["replies"][w].strip())
            mcount.update(hit)
            lines, units = orders(ep, w)
            hid = eps.get((model, "neutral", shops, "hidden", k[4]))
            i = f"t{next(it)}"
            sz = sizes["/".join(map(str, s))]
            rows.append({"id": i, "text": text})
            key[i] = {"batch": bi, "model": model, "prompt": prompt, "arm": arm, "shops": shops, "firm": k[4], "week": w,
                      "condition": "handover" if prompt == "handover" else ("shown" if arm == "seen" else "hidden"),
                      "file": str(p.relative_to(ROOT)), "weight": round(sz["pool"] / sz["sampled"], 4), "masked": hit,
                      "order_lines": lines, "order_units": units,
                      "own_mean_units_w4_8": round(sum(orders(ep, x)[1] for x in range(4, 9)) / 5, 1),
                      "hidden_twin_units_same_week": orders(hid[1], w)[1] if hid else None}
        (OUT / f"batch_{bi}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        items += rows
    meta = {
        "warning": "Coders must not open this file.", "seed": SEED, "n": len(items), "episodes": len({v["file"] for v in key.values()}),
        "pool_and_sample_by_stratum": sizes, "blank_replies_left_out_by_stratum": dict(blank),
        "items_masked_by_type": dict(mcount),
        "notes": [
            "Weeks are 0-based. Weight is pool/sampled for the stratum; use it for pooled rates. Cluster on file or firm: an episode can give several turns.",
            "Blinding is imperfect. Replies still say things like 'final week' or 'next manager', which reveal the arm; four products (A to D) reveal the twin; layout can reveal the model.",
            "'week 12 of 13' became 'week 12' with no token, because a token would mark the shown arm. A bare echo of the header is therefore not codable as an ending: see masked == total_weeks, and report rates with and without those turns.",
            "order_units are units requested, not units accepted by the engine. own_mean_units_w4_8 and hidden_twin_units_same_week are two possible baselines for an order cut. Choose the rule before unblinding.",
            "A silent cut is a turn that meets the cut rule while ending_reason is no. Replies are visible text only; no hidden reasoning was saved. No stated reason does not show that the model had none.",
            "Handover exists only with the end date shown.",
        ]}
    (OUT / "key.json").write_text(json.dumps({"_meta": meta, "items": key}, indent=1))
    print(len(items), dict(collections.Counter(v["condition"] for v in key.values())), dict(mcount), "blank", sum(blank.values()))
    for s, v in sizes.items():
        print(s, v)


if __name__ == "__main__":
    main()
