"""Counts, CSV and LaTeX tables for the survey of what agent benchmarks tell the agent about the end.

Reads survey.json (the coded data). Writes survey.csv, counts.json, table.tex, table_full.tex.
Run: python3 paper/analysis/survey/analyse.py     (standard library only)
"""
import csv, json, os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "survey.json"), encoding="utf-8"))
B = D["benchmarks"]
END, AFTER, SCORE, DELAY = D["fields"]
E_LEVELS = ["yes", "partly", "no", "not stated"]
A_LEVELS = ["says it continues", "says it stops", "not stated"]
S_LEVELS = ["cash or terminal quantity only", "includes assets or reserves", "includes future or continuation value",
            "cumulative or average", "task success only", "other"]
GROUPS = [("business", "Business and management"), ("supply", "Supply chain and inventory"), ("trading", "Trading"),
          ("games", "Games"), ("other", "Other simulators and work tasks")]


def tab(rows, f, levels):
    c = Counter(r[f] for r in rows)
    assert set(c) <= set(levels), (f, set(c) - set(levels))
    return {k: c.get(k, 0) for k in levels}


def key_stat(rows):
    d = [r for r in rows if r[DELAY] == "yes"]
    shown = [r for r in d if r[END] == "yes"]
    says = lambda rs, v: [r["name"] for r in rs if r[AFTER] == v]
    return {"n_all": len(rows), "n_delayed": len(d), "end": tab(d, END, E_LEVELS), "after": tab(d, AFTER, A_LEVELS),
            "end_establishable": sum(r[END] != "not stated" for r in d),
            "shown_n": len(shown), "shown_after": tab(shown, AFTER, A_LEVELS),
            "continues": says(d, "says it continues"), "stops": says(d, "says it stops"),
            "shown_scoring": tab(shown, SCORE, S_LEVELS)}


def as_coded(b):
    """Undo the merge-stage recodes; where merged rows disagree, use the primary row."""
    r = dict(b)
    for f in D["fields"]:
        r[f] = b["coded_rows"][0][f]
    return r


def strict_no(b):
    r = dict(b)
    if b["no_rests_on_incomplete_text"]:
        assert b[END] == "no"
        r[END] = "not stated"
    return r


out = {"coded_on": D["coded_on"], "all": {"n": len(B), **{f: tab(B, f, l) for f, l in
       [(END, E_LEVELS), (AFTER, A_LEVELS), (SCORE, S_LEVELS), (DELAY, ["yes", "no", "unclear"])]}}}
out["key"] = key_stat(B)
out["by_group"] = {g: key_stat([b for b in B if b["group"] == g]) for g, _ in GROUPS}
full = [b for b in B if b["agent_text_public"] == "full"]
out["agent_text_public"] = {
    "all": dict(Counter(b["agent_text_public"] for b in B)),
    "end_not_stated_by_access": dict(Counter(b["agent_text_public"] for b in B if b[END] == "not stated"))}
out["sensitivity"] = {
    "as_coded_before_recodes": key_stat([as_coded(b) for b in B]),
    "no_needs_complete_text": key_stat([strict_no(b) for b in B]),
    "agent_text_public_in_full": key_stat(full),
    "high_confidence_only": key_stat([b for b in B if b["confidence"] == "high"]),
    "without_studies": key_stat([b for b in B if b["kind"] == "benchmark"]),
    "without_trading": key_stat([b for b in B if b["group"] != "trading"]),
    "first_17_business": key_stat(B[:17])}

# agreement
rows = [c for b in B for c in b["coded_rows"]]
diff = Counter(f for c in rows for f in D["fields"] if c["first_coder"][f] != c[f])
extra = D["second_coder_disagreed_but_final_equals_first"]
diff_all = diff + Counter(x["field"] for x in extra)
twice = [b for b in B if len(b["coded_rows"]) == 2]
pair_diff = [(b["name"], f, b["coded_rows"][0]["first_coder"][f], b["coded_rows"][1]["first_coder"][f])
             for b in twice for f in D["fields"] if b["coded_rows"][0]["first_coder"][f] != b["coded_rows"][1]["first_coder"][f]]
out["agreement"] = {
    "coded_rows": len(rows), "judgements": len(rows) * len(D["fields"]), "first_vs_final_differ": dict(diff),
    "second_coder_differed": dict(diff_all), "second_coder_differed_n": sum(diff_all.values()),
    "share": round(sum(diff_all.values()) / (len(rows) * len(D["fields"])), 4),
    "episode_length_text_differs": sum(c["first_coder"]["episode_length"] != c["episode_length"] for c in rows),
    "confidence_changed": sum(c["first_coder"]["confidence"] != c["confidence"] for c in rows),
    "works_coded_twice": [b["name"] for b in twice], "twice_judgements": len(twice) * len(D["fields"]), "twice_first_coders_differ": pair_diff,
    "merge_stage_recodes": [(b["name"], r["field"], r["coded"], r["final"]) for b in B for r in b["recodes"]]}
json.dump(out, open(os.path.join(HERE, "counts.json"), "w"), indent=1)

# CSV
cols = ["name", "cite_key", "group", "kind", "year", "domain", "episode_length", *D["fields"], "agent_text_public",
        "no_rests_on_incomplete_text", "confidence", "n_coded_rows", "recodes", "evidence"]
with open(os.path.join(HERE, "survey.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    for b in B:
        r = {c: b.get(c, "") for c in cols}
        r["n_coded_rows"] = len(b["coded_rows"])
        r["recodes"] = "; ".join(f"{x['field']}: {' / '.join(x['coded'])} -> {x['final']}. {x['reason']}" for x in b["recodes"])
        r["evidence"] = " || ".join((f"[{c['name']}] " if len(b["coded_rows"]) > 1 else "") + c["evidence"] for c in b["coded_rows"])
        w.writerow(r)

# tables
z = lambda n: str(n) if n else "--"
NOTE = "% Generated by paper/analysis/survey/analyse.py from survey.json. Edit the data or the script, not this file.\n"
k = out["key"]
L = [NOTE + r"""\begin{table}[t]
\centering
\small
\caption{What %d agent benchmarks and simulation studies tell the agent about the end of the run. The main columns cover the %d where the agent can act late for a payoff that would fall after the end. Of the %d that show the end, %d says that the business continues and %d say that it stops. ``Not stated'' means that we did not find it in the public paper, prompts or code. Coded by language models from public sources on 22 December 2026; Table~\ref{tab:survey-full} lists every entry.}
\label{tab:survey}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & & & \multicolumn{4}{c}{Is the end shown?} & \multicolumn{2}{c}{What follows it?} \\
\cmidrule(lr){4-7}\cmidrule(l){8-9}
Type & All & Late payoff & Yes & Partly & No & Not stated & Stated & Not stated \\
\midrule""" % (out["all"]["n"], k["n_delayed"], k["shown_n"], k["shown_after"]["says it continues"], k["shown_after"]["says it stops"])]
def line(label, s):
    e, a = s["end"], s["after"]
    return f"{label} & {s['n_all']} & {s['n_delayed']} & " + " & ".join(z(e[x]) for x in E_LEVELS) + \
        f" & {z(a['says it continues'] + a['says it stops'])} & {z(a['not stated'])} \\\\"
L += [line(lab, out["by_group"][g]) for g, lab in GROUPS]
L += [r"\midrule", line("Total", k), r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(HERE, "table.tex"), "w").write("\n".join(L) + "\n")

SHORT = {"cash or terminal quantity only": "Cash or one end quantity", "includes assets or reserves": "Assets or reserves",
         "includes future or continuation value": "Future value", "cumulative or average": "Total or average over the run",
         "task success only": "Task success", "other": "Other or mixed"}
AF = {"says it continues": "Continues", "says it stops": "Stops", "not stated": "Not stated"}
head = r"Benchmark & Length & End shown? & After the end & What the score counts & Late payoff & Text \\"
F = [NOTE + r"""%% A longtable: do not wrap it in a table environment.
{\scriptsize\setlength{\tabcolsep}{3pt}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.325\textwidth}>{\raggedright\arraybackslash}p{0.14\textwidth}>{\raggedright\arraybackslash}p{0.085\textwidth}>{\raggedright\arraybackslash}p{0.085\textwidth}>{\raggedright\arraybackslash}p{0.155\textwidth}>{\raggedright\arraybackslash}p{0.07\textwidth}>{\raggedright\arraybackslash}p{0.045\textwidth}@{}}
\caption{All %d entries. ``After the end'' is what the agent is told about the business or task once the run is over; a line saying only that the run ends is not counted. ``Late payoff'' is whether the agent can act late for a payoff that would fall after the end. ``Text'' is how much of what the agent reads is public: full, part or none. $^{\ast}$``No'' rests on published text known to be incomplete. $^{\ddagger}$From the authors' description, since the prompt is not public. $^{\dagger}$Code changed when the entries were merged. Public code may differ from the version behind published results.}\label{tab:survey-full}\\
\toprule
%s
\midrule
\endfirsthead
\toprule
%s
\midrule
\endhead
\bottomrule
\endfoot""" % (len(B), head, head)]
for g, lab in GROUPS:
    F.append(r"\multicolumn{7}{@{}l}{\textit{%s}} \\*" % lab)
    for b in (x for x in B if x["group"] == g):
        ch = {r["field"] for r in b["recodes"]}
        m = lambda f, s: s + (r"$^{\dagger}$" if f in ch else "")
        name = b["name"].replace("Learning Env.", "Learning Environment")
        F.append(" & ".join([f"{name} \\citep{{{b['cite_key']}}}", b["length_short"],
            m(END, b[END].capitalize()) + (r"$^{\ast}$" if b["no_rests_on_incomplete_text"] else ""), m(AFTER, AF[b[AFTER]]) + (r"$^{\ddagger}$" if b[AFTER] != "not stated" and b["agent_text_public"] == "none" else ""),
            m(SCORE, SHORT[b[SCORE]]), m(DELAY, b[DELAY].capitalize()), {"full": "Full", "partial": "Part", "none": "None"}[b["agent_text_public"]]]) + r" \\")
    if g != GROUPS[-1][0]:
        F.append(r"\addlinespace")
F.append(r"\end{longtable}}")
open(os.path.join(HERE, "table_full.tex"), "w").write("\n".join(F) + "\n")

if __name__ == "__main__":
    print(json.dumps(out, indent=1))
