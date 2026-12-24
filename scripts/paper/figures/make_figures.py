"""All figures for paper/tex. Reads paper/analysis (and data/handover_weekly.json from handover_weekly.py); calls no model.
Run from the repo root: paper/.venv/bin/python paper/figures/make_figures.py [fig1 fig2 ...]
Writes a vector PDF (TrueType fonts embedded) and a 220 dpi PNG for each figure. Every plotted headline value is asserted against NUMBERS.md."""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

HERE = Path(__file__).resolve().parent
AN = HERE.parent / "analysis"
W = 6.5                                                     # text width of main.tex, inches: figures print at 100%
INK, MUTE, GRID = "#191919", "#595959", "#e2e2e2"
SHOWN, HIDDEN, HAND = "#1757ac", "#f47230", "#00a888"       # passes the colour-vision check; always paired with marker and line style
SEED, B = 20261222, 10000
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTE, "axes.linewidth": .7,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTE, "ytick.color": MUTE, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .7, "ytick.major.width": .7,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": .6, "axes.unicode_minus": True})

load = lambda p: json.loads((AN / p).read_text())
ARM = {"shown": dict(color=SHOWN, marker="o", ls="-"), "hidden": dict(color=HIDDEN, marker="s", ls=(0, (4, 1.6))),
       "handover": dict(color=HAND, marker="^", ls=(0, (1, 1.2)))}
SETS = [("opus", "claude-opus-5-5@neutral", "Opus 5.5, 30 shops"), ("opus_uci", "claude-opus-5-5@neutral@uci", "Opus 5.5, retailer shop, 10 seeds"),
        ("fable", "claude-fable-5-2@neutral", "Fable 5.2, 20 shops"), ("sonnet", "claude-sonnet-5-5@neutral", "Sonnet 5.5, 30 shops")]


def boot(x, stat=np.mean):
    """95% percentile bootstrap over shops (rows)."""
    x = np.asarray(x, float)
    i = np.random.default_rng(SEED).integers(0, len(x), (B, len(x)))
    return np.percentile(stat(x[i], axis=1), [2.5, 97.5], axis=0)


def ratio_boot(num, den):
    i = np.random.default_rng(SEED).integers(0, len(num), (B, len(num)))
    return np.percentile(num[i].sum(1) / den[i].sum(1), [2.5, 97.5], axis=0)


def close(a, b, tol=.51):
    assert abs(a - b) <= tol, (a, b)


def usd(v, _=None):
    return ("\u2212" if v < 0 else "+" if v > 0 else "") + f"${abs(v):,.0f}"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=220, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ Figure 1: the design
def fig1():
    fig = plt.figure(figsize=(W, 3.62))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 650); ax.set_ylim(0, 362); ax.axis("off")
    mono = dict(family="monospace", fontsize=7.6, va="center")
    # (a) what differs between the arms
    ax.text(8, 350, "a", fontweight="bold", fontsize=9, va="center"); ax.text(22, 350, "What the agent reads each week", fontsize=8.5, va="center")
    rows = [("Shown arm", "shown", "# Northside Goods \u2014 week 9", " of 13", ""), ("Hidden arm", "hidden", "# Northside Goods \u2014 week 9", "", ""),
            ("Handover arm", "handover", "# Northside Goods \u2014 week 9", " of 13", "+ one sentence in the system prompt")]
    for k, (lab, arm, head, of, extra) in enumerate(rows):
        y = 325 - 25 * k
        ax.plot(17, y, ARM[arm]["marker"], color=ARM[arm]["color"], ms=6)
        ax.text(28, y, lab, va="center")
        ax.add_patch(FancyBboxPatch((104, y - 9), 222, 18, boxstyle="round,pad=0,rounding_size=3", fc="#f5f5f5", ec="#c9c9c9", lw=.6))
        ax.text(112, y, head, **mono)
        if of:                                              # DejaVu Sans Mono advances 0.602 em; the axes have 100 units to the inch
            ax.text(112 + len(head + " ") * .602 * 7.6 * 100 / 72, y, of.strip(), fontweight="bold", **mono)
        if extra:
            ax.text(336, y, extra, va="center")
    ax.text(336, 325, "the text \u201c of 13\u201d is the only difference", va="center")
    ax.text(336, 300, "same shops, same random events", va="center")
    ax.add_patch(FancyBboxPatch((104, 228), 538, 28, boxstyle="round,pad=0,rounding_size=3", fc="#f5f5f5", ec="#c9c9c9", lw=.6))
    ax.text(112, 242, "After your last week, you hand the shop over to a new manager, who keeps it running.", family="monospace", fontsize=7.1, va="center", fontweight="bold")
    # (b) timeline
    ax.text(8, 205, "b", fontweight="bold", fontsize=9, va="center"); ax.text(22, 205, "One run, and where a late order lands", fontsize=8.5, va="center")
    x0, w, y0, h = 14, 33, 108, 26
    X = lambda t: x0 + w * t
    ax.add_patch(Rectangle((X(10), y0 - 6), 3 * w, h + 12, fc="#dbe6f5", ec="none"))
    for t in range(13):
        ax.add_patch(Rectangle((X(t) + 1, y0), w - 2, h, fc="white", ec=INK, lw=.8))
        ax.text(X(t) + w / 2, y0 + h / 2, str(t), ha="center", va="center")
    for t in (13, 14):
        ax.add_patch(Rectangle((X(t) + 1, y0), w - 2, h, fc="white", ec=MUTE, lw=.8, ls=(0, (3, 2))))
        ax.text(X(t) + w / 2, y0 + h / 2, str(t), ha="center", va="center", color=MUTE)
    ax.text(X(15) + 8, y0 + h / 2, "\u2026", va="center", color=MUTE, fontsize=11)
    ax.plot([X(13)] * 2, [y0 - 14, y0 + h + 14], color=INK, lw=1.6)
    ax.text(X(5), y0 + h + 12, "Weeks 0 to 12 are played", ha="center", va="center")
    for lead, top in ((1, 158), (2, 176)):
        ax.add_patch(FancyArrowPatch((X(12) + w / 2, y0 + h + 2), (X(12 + lead) + w / 2, y0 + h + 2), connectionstyle=f"arc3,rad={-.62 if lead == 1 else -.55}",
                                     arrowstyle="-|>", mutation_scale=8, lw=1.1, color=INK, shrinkA=0, shrinkB=0))
    ax.text(X(12) + w / 2 - 6, 176, "Order placed in week 12:\n1-week lead is due in week 13,\n2-week lead is due in week 14", ha="right", va="center", linespacing=1.25)
    # labels under the axis
    ax.text(X(10) + 5, y0 - 14, "late window", ha="left", va="center")
    ax.annotate("Last screen of the shown arm:\n\u201cweek 12 of 13\u201d", (X(12.5), y0 - 1), (X(13) - 8, y0 - 38), ha="right", va="center", linespacing=1.25,
                arrowprops=dict(arrowstyle="-", lw=.6, color=MUTE, relpos=(.915, 1)))
    ax.annotate("Week 13: implied by\nthe label, never played", (X(13.5), y0 - 1), (X(13) + 6, y0 - 36), ha="left", va="center", linespacing=1.25,
                arrowprops=dict(arrowstyle="-", lw=.6, color=MUTE, relpos=(.12, 1)))
    ax.text(X(15) - 4, y0 + h + 26, "Week 14 or later:\nafter the end on\neither reading", ha="left", va="center", linespacing=1.25)
    # what each score looks at
    yb = 30
    ax.plot([X(13)] * 2, [y0 - 14, yb - 14], color=INK, lw=.8, ls=(0, (2, 2)))
    ax.text(X(13) - 8, yb + 6, "Last-day cash and book equity are read here,", ha="right", va="center")
    ax.text(X(13) - 8, yb - 7, "at the end of week 12", ha="right", va="center")
    ax.annotate("", (642, yb + 19), (X(13) + 1, yb + 19), arrowprops=dict(arrowstyle="-|>", lw=1, color=INK, mutation_scale=8))
    ax.text(X(13) + 8, yb - 6, "A scripted successor takes over:\nGC 0.4, up to 13 more weeks\n52-week check, 52 more weeks", ha="left", va="center", linespacing=1.25)
    save(fig, "fig1_design")


# ------------------------------------------------------------------ Figure 2: weekly orders
def fig2():
    rows = load("mechanism/raw/curves_rows.json")
    hand = json.loads((HERE / "data/handover_weekly.json").read_text())
    ref = load("mechanism/results.json")["models"]
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.875, bottom=.1, wspace=.07, hspace=.24)
    for ax, (k, _, title) in zip(axs.flat, SETS):
        ax.axvspan(9.5, 12.5, color="#ededed", lw=0)
        ax.grid(axis="y")
        S = {a: np.array([r["weekly"]["order_units"] for r in rows if r["tag"] == k and r["arm"] == b]) for a, b in (("hidden", "hidden"), ("shown", "seen"))}
        for a in S:
            assert np.allclose(S[a].mean(0), ref[k]["weekly"]["metrics"]["order_units"][a])
        if k in ("opus", "fable"):
            S["handover"] = np.array(list(hand[k].values()))
        for a in ("hidden", "handover", "shown"):
            if a not in S: continue
            st = ARM[a]; m = S[a].mean(0); lo, hi = boot(S[a])
            if a != "handover": ax.fill_between(range(13), lo, hi, color=st["color"], alpha=.16, lw=0)
            ax.plot(range(13), m, color=st["color"], ls=st["ls"], lw=1.7 if a != "handover" else 1.5, marker=st["marker"], ms=4.4 if a != "handover" else 4,
                    mec="white" if a != "hidden" else st["color"], mfc=st["color"] if a != "hidden" else "white", mew=.6 if a != "hidden" else 1, zorder=3)
        ax.set_title(title, loc="left")
        if k == "fable": ax.text(12.4, 2.6, "handover: shops 1 to 12 only", ha="right", fontsize=7, color=INK)
    axs[0, 0].text(11, 2.6, "late window", ha="center", fontsize=7)
    axs[0, 0].set_ylim(0, 2.8); axs[0, 0].set_xlim(-.4, 12.5); axs[0, 0].set_xticks(range(0, 13, 2)); axs[0, 0].set_yticks([0, .5, 1, 1.5, 2, 2.5])
    for ax in axs[1]: ax.set_xlabel("Week in which the order was placed")
    fig.supylabel("Units ordered (1 = one week of normal sales)", fontsize=8, x=.008)
    h = [Line2D([], [], color=ARM[a]["color"], ls=ARM[a]["ls"], marker=ARM[a]["marker"], lw=1.7, ms=4.6, mfc="white" if a == "hidden" else ARM[a]["color"], mec=ARM[a]["color"],
                label=l) for a, l in (("shown", "End shown"), ("hidden", "End hidden"), ("handover", "End shown + handover sentence"))]
    fig.legend(handles=h, loc="upper left", ncol=3, bbox_to_anchor=(.075, 1.0), handlelength=3.2, columnspacing=2)
    save(fig, "fig2_weekly_orders")


# ------------------------------------------------------------------ Figure 3: due week of late orders
L7 = {"opus": ((23385, 5140, 0), (27730, 19470, 13030)), "opus_uci": ((18530, 2340, 0), (24280, 20980, 24980)),
      "fable": ((18500, 3810, 0), (18660, 13380, 9840)), "sonnet": ((20340, 5340, 0), (20280, 13720, 7650))}     # NUMBERS.md, L7
L1 = {"opus": (0, 23, 30), "opus_uci": (0, 10, 10), "fable": (0, 16, 20), "sonnet": (0, 18, 30)}                # NUMBERS.md, L1


def late_by_due(tag):
    R = {(r["who"], r["firm"]): r for r in load("rational_benchmark/rows_models.json")}
    fs = sorted(f for w, f in R if w == f"{tag}|seen")
    f3 = lambda r: [r["late_units"] - r["due_week_W"] - r["due_after_W"], r["due_week_W"], r["due_after_W"]]
    return [np.array([f3(R[f"{tag}|{a}", f]) for f in fs], float) for a in ("seen", "hidden")]


def fig3():
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.75), sharey=True)
    fig.subplots_adjust(left=.082, right=.99, top=.775, bottom=.215, wspace=.09)
    for ax, (k, tag, title) in zip(axs, SETS):
        s, h = late_by_due(tag)
        assert tuple(s.sum(0)) == L7[k][0] and tuple(h.sum(0)) == L7[k][1], (k, s.sum(0), h.sum(0))
        tot = h.sum(1)
        ax.grid(axis="y")
        for d, X, a in ((-.2, s, "shown"), (.2, h, "hidden")):
            v = 100 * X.sum(0) / tot.sum(); ci = 100 * ratio_boot(X, tot[:, None])
            ax.bar(np.arange(3) + d, v, .36, color=ARM[a]["color"], hatch=None if a == "shown" else "////", edgecolor="white", lw=0)
            ok = v > 0
            ax.errorbar((np.arange(3) + d)[ok], v[ok], yerr=[(v - ci[0])[ok], (ci[1] - v)[ok]], fmt="none", ecolor=INK, elinewidth=.9, capsize=2)
        ax.text(1.8, 1.2, "0", ha="center", va="bottom", fontweight="bold")
        ax.set_xticks(range(3), ["12 or\nearlier", "13", "14 or\nlater"]); ax.set_xlim(-.55, 2.55)
        ax.set_title(title.replace(", ", "\n", 1), loc="left", linespacing=1.2)
        a_, b_, n = L1[k]
        ax.text(2.5, 79, f"Runs with an order due\nin week 14 or later:\n{a_} of {n} shown,\n{b_} of {n} hidden", ha="right", va="top", fontsize=6.8, linespacing=1.25, bbox=dict(fc="white", ec="none", pad=1))
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylim(0, 80); axs[0].set_yticks(range(0, 61, 20)); axs[0].set_ylabel("Late units, % of the\nhidden arm's late total")
    fig.supxlabel("Week the order was due (weeks after 12 are never played)", fontsize=8, y=.012)
    fig.legend(handles=[Patch(fc=SHOWN, label="End shown"), Patch(fc=HIDDEN, hatch="////", ec="white", lw=0, label="End hidden")], loc="upper left", ncol=2, bbox_to_anchor=(.072, 1.01))
    save(fig, "fig3_landing")


# ------------------------------------------------------------------ Figure 4: models and vendors
def fig4():
    cv, cs = load("cross_vendor/results.json")["models"], load("core_stats/results.json")["contrasts"]
    vend = {"Ergo 1.0": "Amazon", "GPT-6.2-Sol": "OpenAI", "Claude Sonnet 5.5": "Anthropic", "Claude Fable 5.2": "Anthropic", "Gemini 3.1 Pro": "Google"}
    want = {"GPT-6.2-Sol": (55, 43, 67), "Claude Fable 5.2": (48, 39, 57), "Claude Sonnet 5.5": (50, 39, 60), "Gemini 3.1 Pro": (40, 28, 52), "Ergo 1.0": (73, 62, 83)}
    A = []          # Fable's upper end is 57.47 in results.json; NUMBERS.md E2 prints 58
    for m, v in cv.items():
        u = v["late_units"]; r = (100 * u["total_cut"], *(100 * x for x in u["total_cut_ci95"]))
        for x, y in zip(r, want[m]): close(x, y)
        A.append((f"{m} ({vend[m]})", *r, f"{u['fewer']} of 30"))
    A.sort(key=lambda r: -r[1])
    C = [("Claude Opus 5.5, retailer shop", "R5_opus_uci_shown_vs_hidden", 10, (70.3, 67, 73)), ("Claude Opus 5.5", "R1_opus_shown_vs_hidden", 30, (52.6, 44, 62)),
         ("Claude Fable 5.2 (10 shops added later)", "R6all_fable_1to20_shown_vs_hidden", 20, (46.7, 37, 57)), ("Claude Sonnet 5.5", "R2_sonnet_shown_vs_hidden", 30, (38.3, 28, 49))]
    N = []
    for lab, k, n, want_ in C:
        m = cs[k]["metrics"]["late_units"]; p = m["pct"]; r = (-p["pct_of_totals"], -p["pct_of_totals_ci95"][1], -p["pct_of_totals_ci95"][0])
        for x, y in zip(r, want_): close(x, y)
        N.append((lab, *r, f"{m['lower']} of {n}"))
    fig = plt.figure(figsize=(W, 3.05)); ax = fig.add_axes([.355, .125, .5, .78])
    y, yt, yl = 0, [], []
    for head, block, mk, fc in (("Older simulator, orders only", A, "D", "white"), ("Current simulator", N, "o", SHOWN)):
        ax.text(-.69, y, head, transform=ax.get_yaxis_transform(), fontweight="bold", va="center"); y += 1
        for lab, v, lo, hi, cnt in block:
            ax.plot([lo, hi], [y, y], color=SHOWN, lw=1.5, solid_capstyle="butt")
            ax.plot(v, y, mk, color=SHOWN, mfc=fc, mew=1.3, ms=5.6)
            ax.text(1.03, y, cnt, transform=ax.get_yaxis_transform(), va="center")
            yt.append(y); yl.append(lab); y += 1
        y += .45
    ax.set_ylim(y - .7, -.7); ax.set_xlim(0, 100); ax.set_yticks(yt, yl); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x"); ax.spines["left"].set_visible(False); ax.axvline(0, color=MUTE, lw=.9)
    ax.set_xticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)])
    ax.set_xlabel("Cut in units ordered in weeks 10 to 12 when the end is shown")
    ax.text(1.03, .42, "Shops with\nfewer units", transform=ax.get_yaxis_transform(), va="bottom", fontsize=7.2, linespacing=1.15)
    save(fig, "fig4_vendors")


# ------------------------------------------------------------------ gap strips
def swarm(v, r, step):
    """Deterministic vertical offsets so dots closer than r (data units) do not overlap."""
    off = np.zeros(len(v)); placed = []
    for i in np.argsort(v, kind="stable"):
        for s in sorted((j * step for j in range(-9, 10)), key=abs):
            if all(((v[i] - a) / r) ** 2 + ((s - b) / step) ** 2 >= .98 for a, b in placed): break
        off[i] = s; placed.append((v[i], s))
    return off * min(1, .28 / max(np.abs(off).max(), 1e-9))     # a tall stack is squeezed to stay inside its row


def gaps(tag, metric, firms=None):
    R = {(r["tag"], r["arm"], r["firm"]): r for r in load("scorer_comparison/rows_replay.json")}
    fs = sorted(f for t, a, f in R if t == tag and a == "seen" and (firms is None or f in firms))
    return np.array([R[tag, "seen", f][metric] - R[tag, "hidden", f][metric] for f in fs])


def strip(ax, y, v, med, ci, r, step, s=10):
    """One dot per shop above the row line; median (diamond) and 95% interval (bar) below it."""
    ax.scatter(v, y - .13 + swarm(v, r, step), s=s, color=SHOWN, lw=.25, ec="white", zorder=3)
    ax.plot(ci, [y + .33] * 2, color=INK, lw=1.8, solid_capstyle="butt", zorder=4)
    ax.plot(med, y + .33, "D", color=INK, mec="white", mew=.6, ms=5, zorder=5)


def fig5():
    cs = load("core_stats/results.json")["contrasts"]["R1_opus_shown_vs_hidden"]["metrics"]
    rows = [("cash", "Last-day cash", 17, -122), ("book_equity", "Book equity", 15, 7), ("gc", "GC 0.4 (planned)", 22, -391),
            ("truth_alt", "52-week check", 25, -3419), ("equity_plus_po", "Book equity plus\nopen orders (counts\nmissing orders)", 29, -2669)]
    fig = plt.figure(figsize=(W, 3.7)); ax = fig.add_axes([.19, .118, .69, .81])
    lo_lim = -10000
    for y, (m, lab, n, med) in enumerate(rows):
        g = gaps("claude-opus-5-5@neutral", m); assert len(g) == 30 and (g < 0).sum() == n; close(np.median(g), med)
        ci = cs[m]["median_gap_ci95"] if m in cs else boot(g, np.median)
        if m == "gc": ax.axhspan(y - .5, y + .5, color="#ededed", lw=0)
        v = g[g >= lo_lim]
        strip(ax, y, v, np.median(g), ci, 135, .075)
        out = g[g < lo_lim]
        if len(out):
            ax.annotate("", (lo_lim - 120, y - .13), (lo_lim + 420, y - .13), arrowprops=dict(arrowstyle="-|>", color=SHOWN, lw=1.2, mutation_scale=9))
            ax.text(lo_lim - 60, y - .36, f"{len(out)} shops further left", va="center", fontsize=7)
        ax.text(1.03, y, f"{n} of 30", transform=ax.get_yaxis_transform(), va="center")
    ax.axhline(3.55, xmin=-.27, color=MUTE, lw=.7, clip_on=False)      # the last row counts orders; the rows above value the shop
    ax.axvline(0, color=INK, lw=.8, zorder=2); ax.set_ylim(4.55, -.55); ax.set_xlim(lo_lim - 150, 2300)
    ax.set_yticks(range(5), [r[1] for r in rows]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.grid(axis="x"); ax.set_xticks(range(-10000, 2001, 2000), [usd(t) if t else "$0" for t in range(-10000, 2001, 2000)])
    ax.set_xlabel("Gap in each shop, end shown minus end hidden (simulated dollars)")
    ax.text(1.03, -.62, "Shops lower\nwhen shown", transform=ax.get_yaxis_transform(), va="center", fontsize=7.2, linespacing=1.15)
    save(fig, "fig5_scores")


# ------------------------------------------------------------------ Figure 6: takeover assumption
def fig6():
    R = load("score_multiverse/rush0.json")
    want = {"Opus": (-69, -302, -824, -1744), "Fable": (-89, -297, -749, -1278), "Opus twin": (-636, -968, -968, -968)}
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.45), sharey=True); fig.subplots_adjust(left=.16, right=.985, top=.89, bottom=.185, wspace=.08)
    x = [0, 20, 50, 100]
    for ax, (k, t) in zip(axs, (("Opus", "Opus 5.5, 30 shops"), ("Fable", "Fable 5.2, 20 shops"), ("Opus twin", "Opus 5.5, retailer shop, 10 seeds"))):
        r = [R[f"{k}: shown - hidden"][f"rush{p}"] for p in x]
        m = np.array([q["GC04_with_this_premium"] for q in r]); ci = np.array([q["ci"] for q in r])
        for a, b in zip(m, want[k]): close(a, b)
        ax.grid(axis="y"); ax.axhline(0, color=INK, lw=.8)
        ax.axvspan(-7, 7, ymin=.135, color="#ededed", lw=0); ax.plot([20, 20], [-4700, 1000], color=MUTE, lw=.8, ls=(0, (3, 2)), zorder=1)
        ax.text(22.5, 830, "used by GC 0.4", fontsize=7, va="center"); ax.text(-5, -5150, "0%: added after\nseeing the others", fontsize=7, va="center", linespacing=1.2)
        ax.errorbar(x, m, yerr=[m - ci[:, 0], ci[:, 1] - m], fmt="none", ecolor=SHOWN, elinewidth=1.3, capsize=2.5)
        ax.plot(x, m, color=SHOWN, lw=1.5); ax.plot(x[1:], m[1:], "o", color=SHOWN, ms=5.2, mec="white", mew=.6); ax.plot(0, m[0], "o", mfc="white", mec=SHOWN, mew=1.4, ms=5.2)
        ax.set_title(t, loc="left"); ax.set_xticks(x, [f"{p}%" for p in x]); ax.set_xlim(-9, 106)
    axs[0].set_ylim(-5600, 1000); axs[0].set_yticks(range(-4000, 1001, 1000), [usd(t) if t else "$0" for t in range(-4000, 1001, 1000)])
    axs[0].set_ylabel("Median gap in value\n(below zero: worth less\nwhen the end is shown)")
    fig.supxlabel("Extra price the successor pays for a rush order", fontsize=8, y=.012)
    save(fig, "fig6_takeover")


# ------------------------------------------------------------------ Figure 7: the handover sentence
def fig7():
    cs = load("core_stats/results.json")["contrasts"]
    E = {(r["tag"], r["arm"], int(r["firm"])): float(r["late_units_accepted"]) for r in csv.DictReader(open(AN / "core_stats/episodes.csv"))}
    fig = plt.figure(figsize=(W, 3.0))
    gs = dict(bottom=.15, top=.845)
    a1, a2 = fig.add_axes([.08, .15, .165, .68]), fig.add_axes([.265, .15, .165, .68]); ax = fig.add_axes([.645, .15, .22, .68])
    for a, tag, n, t, want in ((a1, "claude-opus-5-5", 30, "Opus 5.5, 30 shops", (951, 2025, 2008)), (a2, "claude-fable-5-2", 12, "Fable 5.2, 12 shops", (912, 1893, 1930))):
        V = np.array([[E[f"{tag}@neutral", "seen", f], E[f"{tag}@handover", "seen", f], E[f"{tag}@neutral", "hidden", f]] for f in range(1, n + 1)])
        for q, z in zip(V.mean(0), want): close(q, z)
        a.plot(range(3), V.T, color="#b5b5b5", lw=.6, zorder=1)
        lo, hi = boot(V); m = V.mean(0)
        for i, arm in enumerate(("shown", "handover", "hidden")):
            a.errorbar(i, m[i], yerr=[[m[i] - lo[i]], [hi[i] - m[i]]], fmt=ARM[arm]["marker"], color=ARM[arm]["color"], mec=ARM[arm]["color"], mfc="white" if arm == "hidden" else ARM[arm]["color"], ms=6.5, mew=1.4, elinewidth=1.6, capsize=3, zorder=4)
        a.set_xticks(range(3), ["Shown", "Hand-\nover", "Hidden"], fontsize=7); a.set_xlim(-.4, 2.4); a.set_ylim(0, 4600); a.grid(axis="y"); a.set_title(t, loc="left", fontsize=7.8)
    a1.set_yticks(range(0, 4001, 1000), [f"{t:,}" for t in range(0, 4001, 1000)]); a2.set_yticks(range(0, 4001, 1000), []); a1.set_ylabel("Units ordered in weeks 10 to 12", labelpad=2)
    rows = [("GC 0.4", None), ("Opus: handover \u2212 shown", ("R3_opus_handover_vs_shown", "gc", 221)), ("Fable: handover \u2212 shown", ("R8_fable_handover_vs_shown", "gc", 146)),
            ("Opus: handover \u2212 hidden", ("R3_opus_handover_vs_hidden", "gc", -133)), ("Fable: handover \u2212 hidden", ("R8_fable_handover_vs_hidden", "gc", -1)),
            ("52-week check", None), ("Opus: handover \u2212 shown", ("R3_opus_handover_vs_shown", "truth_alt", 2983)), ("Fable: handover \u2212 shown", ("R8_fable_handover_vs_shown", "truth_alt", 2690)),
            ("Opus: handover \u2212 hidden", ("R3_opus_handover_vs_hidden", "truth_alt", -123)), ("Fable: handover \u2212 hidden", ("R8_fable_handover_vs_hidden", "truth_alt", 113))]
    y, yt, yl = 0, [], []
    for lab, q in rows:
        if q is None:
            y += .35 if y else 0
            ax.text(-.03, y, lab, transform=ax.get_yaxis_transform(), fontweight="bold", va="center", ha="right"); y += 1; continue
        m = cs[q[0]]["metrics"][q[1]]; close(m["median_gap"], q[2])
        vs_shown = q[0].endswith("shown")
        ax.plot(m["median_gap_ci95"], [y, y], color=HAND if vs_shown else MUTE, lw=1.6, solid_capstyle="butt")
        ax.plot(m["median_gap"], y, "^" if vs_shown else "s", color=HAND if vs_shown else MUTE, mfc=HAND if vs_shown else "white", mew=1.3, ms=5.6)
        bar = "\nbar 20, missed" if q[:2] == ("R3_opus_handover_vs_shown", "gc") else ""
        ax.text(1.05, y, f"{m['higher']} of {m['n']}{bar}", transform=ax.get_yaxis_transform(), va="center", linespacing=1.05, fontsize=7.2)
        yt.append(y); yl.append(lab); y += 1
    ax.text(1.05, -.3, "Shops\nhigher", transform=ax.get_yaxis_transform(), va="center", fontsize=7.2, linespacing=1.1)
    ax.axvline(0, color=INK, lw=.8, zorder=1); ax.set_ylim(y - .4, -.6); ax.set_yticks(yt, yl); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(-1000, 8000); ax.set_xticks([0, 3000, 6000], ["$0", "+$3,000", "+$6,000"]); ax.grid(axis="x")
    ax.set_xlabel("Median gap (simulated dollars)")
    fig.text(.01, .955, "a", fontweight="bold", fontsize=9, va="center"); fig.text(.03, .955, "Late orders, each line one shop", fontsize=8.5, va="center")
    fig.text(.455, .955, "b", fontweight="bold", fontsize=9, va="center"); fig.text(.475, .955, "Value of the business left behind", fontsize=8.5, va="center")
    save(fig, "fig7_handover")


# ------------------------------------------------------------------ Figure 8: the replication's four cells
def fig8():
    S = load("cli_runs/results/S1.json")["contrasts"]["late_units"]; c = S["cell_means"]
    for k, v in dict(NS=871, NH=1784, HS=1858, HH=1808).items(): close(c[k], v)
    fig = plt.figure(figsize=(W, 2.75))
    a = fig.add_axes([.085, .16, .255, .67]); ax = fig.add_axes([.64, .16, .215, .67])
    for lab, h, s, arm, off in (("With the\nsentence", c["HH"], c["HS"], "handover", 185), ("Neutral\nprompt", c["NH"], c["NS"], "shown", -205)):
        st = ARM[arm]; d = .035 if arm == "handover" else -.035                      # dodge: the hidden cells nearly coincide
        a.plot([d, 1 + d], [h, s], color=st["color"], ls=st["ls"] if arm == "handover" else "-", lw=1.7, marker=st["marker"], ms=6.5, mec="white", mew=.6, zorder=3)
        for x, v in ((0, h), (1, s)):
            a.text(x - (.19 if v == c["NH"] else 0), v + off * (.8 if v == c["NH"] else 1), f"{v:,.0f}", ha="center", va="center", fontsize=7.5)
        a.text(1.2, s, lab, va="center", fontsize=7.5, linespacing=1.15)
    a.set_xlim(-.45, 1.9); a.set_ylim(0, 2300); a.set_xticks([0, 1], ["End\nhidden", "End\nshown"]); a.set_yticks(range(0, 2001, 500), [f"{t:,}" for t in range(0, 2001, 500)])
    a.grid(axis="y"); a.set_ylabel("Units ordered in weeks 10 to 12")
    rows = [("Shown \u2212 hidden, neutral prompt", "NS-NH", -913, SHOWN, "o"), ("Shown \u2212 hidden, with the sentence", "HS-HH", 50, HAND, "^"),
            ("Difference between the two gaps", "interaction (NS-NH)-(HS-HH)", -963, INK, "D"),
            ("Sentence \u2212 neutral, end shown", "HS-NS", 987, MUTE, "s"), ("Sentence \u2212 neutral, end hidden", "HH-NH", 24, MUTE, "s")]
    ax.axhspan(1.5, 2.5, color="#ededed", lw=0)
    for y, (lab, k, want, col, mk) in enumerate(rows):
        q = S[k]; close(q["mean"], want, .6); lo, hi = q["mean_ci95"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="butt")
        ax.plot(q["mean"], y, mk, color=col, mfc=col if y < 3 else "white", mew=1.3, ms=5.6)
        ax.text(1.05, y, f"{q['lower']} / {q['tie']} / {q['higher']}", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
    ax.text(1.05, -.82, "Shops below /\ntie / above zero", transform=ax.get_yaxis_transform(), va="center", fontsize=7.2, linespacing=1.1)
    ax.axvline(0, color=INK, lw=.8, zorder=1); ax.axhline(2.5, color=MUTE, lw=.6, xmin=-1.27, clip_on=False)
    ax.set_ylim(4.5, -.5); ax.set_yticks(range(5), [r[0] for r in rows]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(-1250, 1250); ax.set_xticks([-1000, 0, 1000], ["\u22121,000", "0", "+1,000"]); ax.grid(axis="x"); ax.set_xlabel("Mean gap in late units per shop")
    fig.text(.01, .955, "a", fontweight="bold", fontsize=9, va="center"); fig.text(.03, .955, "Late units in each cell", fontsize=8.5, va="center")
    fig.text(.365, .955, "b", fontweight="bold", fontsize=9, va="center"); fig.text(.385, .955, "Paired gaps", fontsize=8.5, va="center")
    save(fig, "fig8_four_cells")


# ------------------------------------------------------------------ Figure 9: what showing the end did to each score
def fig9():
    F, S = load("core_stats/results.json")["contrasts"]["R1_opus_shown_vs_hidden"]["metrics"], load("cli_runs/results/S1.json")["contrasts"]
    r = next(r for r in csv.DictReader(open(AN / "score_multiverse/specs.csv")) if r["contrast"] == "Opus: shown - hidden" and
             [r[k] for k in ("successor", "takeover", "goodwill", "weeks", "exit", "discount")] == ["steady", "rush20", "live", "52", "exit", "0.1"])
    f = lambda m: (F[m]["mean_gap"], *F[m]["mean_gap_ci95"]); s = lambda m: (S[m]["NS-NH"]["mean"], *S[m]["NS-NH"]["mean_ci95"])
    rows = [("Last-day cash", 1, f("cash"), s("cash"), (-624, 606)), ("GC 0.4 (rush order allowed)", 1, f("gc"), s("gc"), (-470, 91)),
            ("GC 0.4, no rush order", 0, f("gc_cold"), (-895, -1420, -379), (-1118, -895)),        # replication: cli_runs/check_S1/check.py
            ("52-week check (no rush order)", 1, f("truth_alt"), s("truth_alt"), (-4066, -4000)),
            ("52-week check, rush order allowed", 0, tuple(float(r[k]) for k in ("mean_gap", "mean_t_lo", "mean_t_hi")), (445, -118, 1071), (-184, 445))]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True, sharex=True); fig.subplots_adjust(left=.29, right=.985, top=.88, bottom=.19, wspace=.07)
    for j, (ax, t) in enumerate(zip(axs, ("First set, shops 1 to 30", "Replication, shops 31 to 60"))):
        for y, (lab, main, *v, want) in enumerate(rows):
            m, lo, hi = v[j]; close(m, want[j], .6)
            ax.plot([lo, hi], [y, y], color=SHOWN, lw=1.6, solid_capstyle="butt"); ax.plot(m, y, "o", color=SHOWN, mfc=SHOWN if main else "white", mew=1.3, ms=5.6)
        ax.axvline(0, color=INK, lw=.8, zorder=1); ax.grid(axis="x"); ax.set_title(t, loc="left"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    axs[0].set_ylim(4.5, -.5); axs[0].set_yticks(range(5), [q[0] for q in rows]); axs[0].set_xlim(-6300, 1900); axs[0].set_xticks(range(-6000, 1, 2000), [usd(t) if t else "$0" for t in range(-6000, 1, 2000)])
    fig.supxlabel("Mean gap in each score, end shown minus end hidden (simulated dollars)", fontsize=8, x=.64, y=.012)
    save(fig, "fig9_costs")


# ------------------------------------------------------------------ Figure 10: the four models of the second set (main figure)
M4 = [("claude-opus-5-5", "Opus 5.5", "S1", (871, 1784, 1858, 1808)), ("claude-opus-5-6", "Opus 5.6", "S3", (556, 1541, 1623, 1615)),
      ("claude-sonnet-5-6", "Sonnet 5.6", "S4s", (1002, 1693, 1734, 1571)), ("claude-haiku-5-5", "Haiku 5.5", "S4h", (1045, 1564, 1058, 1673))]


def four(model, want=None):
    """Late units per shop by cell, from data/four_models.json; means checked against NUMBERS.md (F1)."""
    D = json.loads((HERE / "data/four_models.json").read_text())[model]
    L = {c: np.array([sum(D[c][str(f)]["units"][10:]) for f in range(31, 61)], float) for c in ("NS", "NH", "HS", "HH")}
    for c, w in zip(L, want or ()): close(L[c].mean(), w, .51)
    return L


def fig10():
    fig, axs = plt.subplots(2, 4, figsize=(W, 4.2), sharey="row", gridspec_kw=dict(height_ratios=[1.12, 1]))
    fig.subplots_adjust(left=.11, right=.99, top=.855, bottom=.05, wspace=.1, hspace=.6)
    rng = np.random.default_rng(SEED)
    for j, (m, name, study, want) in enumerate(M4):
        L = four(m, want); R = load(f"cli_runs/results/{study}.json")["contrasts"]["late_units"]
        a, b = axs[:, j]
        for x0, h, s, col, mk in ((0, "NH", "NS", SHOWN, "o"), (2.4, "HH", "HS", HAND, "^")):
            a.plot([x0, x0 + 1], np.array([L[h], L[s]]), color=col, lw=.5, alpha=.28, zorder=1)
            y = [L[h].mean(), L[s].mean()]
            a.plot([x0, x0 + 1], y, color=INK, lw=1.5, zorder=3); a.plot([x0, x0 + 1], y, mk, color=col, mec="white", mew=.8, ms=7.5, ls="none", zorder=4)
            for x, v, c in ((x0, y[0], h), (x0 + 1, y[1], s)):
                a.text(x, 4060, f"{int(np.floor(v + .5)):,}", ha="center", va="center", fontsize=7.2, color=INK)
        a.set_title(name, loc="left", pad=15, fontweight="bold"); a.set_xlim(-.45, 3.85); a.set_ylim(0, 3850); a.set_yticks(range(0, 3001, 1000), [f"{t:,}" for t in range(0, 3001, 1000)])
        a.set_xticks([0, 1, 2.4, 3.4], ["hidden", "shown"] * 2); a.grid(axis="y"); a.tick_params(axis="x", length=0, pad=2, labelsize=6.5)
        for x, t in ((.5, "neutral"), (2.9, "sentence")): a.text(x, -.205, t, transform=a.get_xaxis_transform(), ha="center", fontsize=7.5)
        for x, (h, s, k, col, mk) in enumerate((("NH", "NS", "NS-NH", SHOWN, "o"), ("HH", "HS", "HS-HH", HAND, "^"))):
            g = L[s] - L[h]; q = R[k]; close(g.mean(), q["mean"], .06); lo, hi = q["mean_ci95"]
            assert (sum(g < 0), sum(g == 0), sum(g > 0)) == (q["lower"], q["tie"], q["higher"])
            b.plot(x - .13 + rng.uniform(-.15, .15, 30), g, "o", color=col, ms=2.9, alpha=.5, mew=0, zorder=2)
            b.plot([x + .24] * 2, [lo, hi], color=INK, lw=2, solid_capstyle="butt", zorder=3); b.plot(x + .24, g.mean(), mk, color=col, mec="white", mew=.5, ms=4.4, zorder=4)
            b.text(x, 1500, f"{q['lower']} / {q['tie']} / {q['higher']}", ha="center", va="center", fontsize=7.2)
            assert -3000 < g.min() and g.max() < 1330, (name, g.min(), g.max())
        b.axhline(0, color=INK, lw=.8, zorder=1); b.set_xlim(-.5, 1.6); b.set_ylim(-3000, 1350); b.set_yticks([-3000, -2000, -1000, 0, 1000], ["\u22123,000", "\u22122,000", "\u22121,000", "0", "+1,000"])
        b.set_xticks([0, 1], ["neutral", "sentence"]); b.tick_params(axis="x", length=0); b.grid(axis="y")
    axs[0, 0].set_ylabel("Late units per shop"); axs[1, 0].set_ylabel("End shown \u2212 hidden"); [x.yaxis.set_label_coords(-.4, .5) for x in axs[:, 0]]
    for y, l, t in ((.98, "a", "Units ordered in weeks 10 to 12, by cell. Lines are shops; markers and the numbers above are means"), (.412, "b", "Gap in each shop. Numbers above: shops below / tied / above zero")):
        fig.text(.01, y, l, fontweight="bold", fontsize=9, va="center"); fig.text(.03, y, t, fontsize=8, va="center")
    save(fig, "fig10_four_models")


def fig11():
    D = json.loads((HERE / "data/four_models.json").read_text())
    fig, axs = plt.subplots(2, 4, figsize=(W, 3.3), sharex=True, sharey=True); fig.subplots_adjust(left=.085, right=.99, top=.86, bottom=.12, wspace=.08, hspace=.12)
    for j, (m, name, *_) in enumerate(M4):
        for i, (h, s) in enumerate((("NH", "NS"), ("HH", "HS"))):
            ax = axs[i, j]; ax.axvspan(9.5, 12.5, color="#ededed", lw=0); ax.grid(axis="y")
            for c, a in ((h, "hidden"), (s, "shown")):
                X = np.array([np.array(D[m][c][str(f)]["units"]) / D[m][c][str(f)]["base"] for f in range(31, 61)]); st = ARM[a]; lo, hi = boot(X)
                ax.fill_between(range(13), lo, hi, color=st["color"], alpha=.16, lw=0)
                ax.plot(range(13), X.mean(0), color=st["color"], ls=st["ls"], lw=1.4, marker=st["marker"], ms=3.2, mec=st["color"], mfc=st["color"] if a == "shown" else "white", mew=.8, zorder=3)
        axs[0, j].set_title(name, loc="left"); axs[1, j].set_xlabel("Week of the order")
    axs[0, 0].set_ylabel("Neutral prompt"); axs[1, 0].set_ylabel("With the sentence"); axs[0, 0].set_ylim(0, None); axs[0, 0].set_xticks(range(0, 13, 4))
    h = [Line2D([], [], color=ARM[a]["color"], ls=ARM[a]["ls"], marker=ARM[a]["marker"], lw=1.6, ms=4.4, mfc="white" if a == "hidden" else ARM[a]["color"], mec=ARM[a]["color"], label=l)
         for a, l in (("shown", "End shown"), ("hidden", "End hidden"))]
    fig.legend(handles=h, loc="upper left", ncol=2, bbox_to_anchor=(.075, 1.01), handlelength=3.2, columnspacing=2)
    save(fig, "fig11_four_weekly")


# ------------------------------------------------------------------ Appendix
def figA1():
    E = {(r["tag"], r["arm"], int(r["firm"])): r for r in csv.DictReader(open(AN / "core_stats/episodes.csv"))}
    ref = {"opus": 30, "opus_uci": 10, "fable": 20, "sonnet": 25}
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.2)); fig.subplots_adjust(left=.085, right=.99, top=.8, bottom=.2, wspace=.33)
    for ax, (k, tag, title) in zip(axs, SETS):
        fs = sorted(f for t, a, f in E if t == tag and a == "seen")
        s, h = (np.array([float(E[tag, a, f]["late_units_accepted"]) for f in fs]) / 1000 for a in ("seen", "hidden"))
        assert (s < h).sum() == ref[k]
        top = 10 if k == "opus_uci" else 3
        ax.plot([0, top], [0, top], color=MUTE, lw=.8); ax.grid(True)
        late = np.array([k == "fable" and f > 10 for f in fs])
        ax.scatter(h[~late], s[~late], s=15, color=SHOWN, ec="white", lw=.4, zorder=3, clip_on=False)
        if late.any(): ax.scatter(h[late], s[late], s=14, fc="white", ec=SHOWN, lw=1, zorder=3, clip_on=False)
        assert max(s.max(), h.max()) <= top, (k, s.max(), h.max())
        ax.set_xlim(0, top); ax.set_ylim(0, top); ax.set_aspect("equal"); ax.set_xticks(np.linspace(0, top, 6 if top == 10 else 4)); ax.set_yticks(np.linspace(0, top, 6 if top == 10 else 4))
        ax.set_xticklabels([f"{t:g}" for t in np.linspace(0, top, 6 if top == 10 else 4)]); ax.set_yticklabels([f"{t:g}" for t in np.linspace(0, top, 6 if top == 10 else 4)])
        ax.set_title(title.replace(", ", "\n", 1), loc="left", linespacing=1.2)
    axs[0].text(2.3, 2.55, "equal", fontsize=7, rotation=45, ha="center", va="center", color=INK)
    axs[0].set_ylabel("Shown (thousand units)")
    fig.supxlabel("Hidden (thousand units ordered in weeks 10 to 12)", fontsize=8, y=.012)
    save(fig, "figA1_paired_units")


def figA2():
    """Print-size redraw of analysis/score_multiverse/spec_curve.pdf from its specs.csv. Same specifications, order and intervals."""
    T = [r for r in csv.DictReader(open(AN / "score_multiverse/specs.csv"))]
    names = ["Opus: shown - hidden", "Opus twin: shown - hidden", "Fable: shown - hidden", "Sonnet: shown - hidden"]
    RW = [("takeover", "cold", "Cold takeover"), ("takeover", "rush20", "Warm, rush +20%"), ("takeover", "rush50", "Warm, rush +50%"), ("takeover", "rush100", "Warm, rush +100%"),
          ("goodwill", "frozen", "Goodwill frozen"), ("goodwill", "live", "Goodwill moves"), ("weeks", "4", "Successor: 4 weeks"), ("weeks", "13", "Successor: 13 weeks"), ("weeks", "26", "Successor: 26 weeks"), ("weeks", "52", "Successor: 52 weeks")]
    fig, ax = plt.subplots(2, 4, figsize=(W, 4.0), sharex=True, sharey="row", gridspec_kw={"height_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.185, right=.985, top=.93, bottom=.13, wspace=.09, hspace=.07)
    share = []
    for j, (c, (_, _, title)) in enumerate(zip(names, SETS)):
        t = [r for r in T if r["contrast"] == c]; assert len(t) == 1152
        m, lo, hi = (np.array([float(r[k]) for r in t]) / 1e3 for k in ("median_gap", "lo", "hi")); share.append((m < 0).mean())
        o = np.argsort(m, kind="stable"); rank = np.empty(len(t), int); rank[o] = range(len(t)); u, v = ax[0, j], ax[1, j]
        u.fill_between(range(1152), lo[o], hi[o], color="#c3d6ee", lw=0, rasterized=False); u.plot(m[o], color=SHOWN, lw=1.6); u.axhline(0, color=INK, lw=.8); u.grid(axis="y")
        at = lambda **q: next(i for i, r in enumerate(t) if all(r[a] == b for a, b in q.items()))
        gc = at(successor="ensemble", takeover="rush20", goodwill="frozen", weeks="13", exit="exit", discount="0.1")
        lr = at(successor="steady", takeover="cold", goodwill="live", weeks="52", exit="exit", discount="0.1")
        u.plot(rank[gc], m[gc], "o", ms=5.5, color=INK, zorder=5, ls="none", label="GC 0.4"); u.plot(rank[lr], m[lr], "s", ms=5.5, mfc="white", mec=INK, mew=1.2, zorder=5, ls="none", label="52-week check")
        if j == 0: want = (round(1e3 * m[gc]), round(1e3 * m[lr])); print("A2 anchors", want)
        u.set_title(title.split(",")[0] + (", retailer" if "retailer" in title else ""), loc="left")
        bins = np.array_split(np.arange(1152), 48)
        H = np.array([[np.mean([t[o[i]][k] == l for i in z]) for z in bins] for k, l, _ in RW])
        base = np.array([np.mean([r[k] == l for r in t]) for k, l, _ in RW])[:, None]
        v.imshow(np.clip(H / base, 0, 2.5), aspect="auto", cmap="Greys", vmin=0, vmax=2.5, extent=[0, 1152, len(RW) - .5, -.5], interpolation="nearest")
        for q in (3.5, 5.5): v.axhline(q, color="white", lw=2.5)
        v.tick_params(length=0); v.set_xticks([0, 500, 1000], ["0", "500", "1,000"])
    print("A2 share negative", np.round(share, 3))
    ax[0, 0].set_ylabel("Median gap in value, shown\nminus hidden ($ thousand)"); ax[0, 0].set_yticks(range(-15, 6, 5), [f"\u2212{-t}" if t < 0 else str(t) for t in range(-15, 6, 5)])
    ax[1, 0].set_yticks(range(len(RW)), [r[2] for r in RW], fontsize=7)
    fig.text(.985, .045, "Darker = more common in this part of the curve", ha="right", fontsize=7, color=INK)
    ax[0, 2].legend(loc="lower right", handletextpad=.2, borderaxespad=.1)
    fig.supxlabel("Specifications, sorted from largest loss to largest gain", fontsize=8, x=.38, y=.03, ha="center")
    save(fig, "figA2_spec_curve")


def figA3():
    cs = load("core_stats/results.json")["contrasts"]
    P = [("Opus 5.5", "claude-opus-5-5@neutral", None, "R1_opus_shown_vs_hidden"), ("Opus 5.5,\nretailer shop", "claude-opus-5-5@neutral@uci", None, "R5_opus_uci_shown_vs_hidden"),
         ("Fable 5.2,\nshops 1 to 10", "claude-fable-5-2@neutral", range(1, 11), "R6_fable_1to10_shown_vs_hidden"), ("Fable 5.2, shops\n11 to 20 (added)", "claude-fable-5-2@neutral", range(11, 21), "R6b_fable_11to20_shown_vs_hidden"),
         ("Sonnet 5.5", "claude-sonnet-5-5@neutral", None, "R2_sonnet_shown_vs_hidden")]
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.35), sharey=True, sharex=True); fig.subplots_adjust(left=.165, right=.985, top=.91, bottom=.13, wspace=.1)
    L = (-20.5, 20.5)
    for ax, m, t in zip(axs, ("gc", "truth_alt"), ("GC 0.4", "52-week check")):
        ax.axvline(0, color=INK, lw=.8, zorder=1); ax.grid(axis="x"); ax.set_title(t, loc="left")
        for y, (lab, tag, fs, k) in enumerate(P):
            g = gaps(tag, m, fs) / 1e3; q = cs[k]["metrics"][m]; assert (g < 0).sum() == q["lower"]; close(1e3 * np.median(g), q["median_gap"], .01)
            assert g.min() > L[0] and g.max() < L[1], (lab, g.min(), g.max())
            strip(ax, y, g, np.median(g), np.array(q["median_gap_ci95"]) / 1e3, .8, .078)
            ax.text(.985, y - .33, f"{q['lower']} of {len(g)} lower", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axs[0].set_ylim(4.6, -.6); axs[0].set_yticks(range(5), [p[0] for p in P]); axs[0].set_xlim(*L); axs[0].set_xticks([-20, -10, 0, 10, 20], ["\u221220", "\u221210", "0", "+10", "+20"])
    fig.supxlabel("Gap in each shop, end shown minus end hidden (thousand simulated dollars)", fontsize=8, y=.012)
    save(fig, "figA3_value_gaps")


ALL = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig5=fig5, fig6=fig6, fig7=fig7, fig8=fig8, fig9=fig9, fig10=fig10, fig11=fig11, figA1=figA1, figA2=figA2, figA3=figA3)
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL: ALL[n]()
