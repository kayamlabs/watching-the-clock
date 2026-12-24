"""Turn the episodes into a one-page report card."""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

from .core import ARMS, Adapter, end_hints
from .stats import compare, holm, mean

WIDTH = 96


class Report:
    def __init__(self, env: Adapter, agent_name: str, seeds: list, arms: list[str], repeats: int,
                 episodes: list[dict], replay: tuple[int, int] = (0, 0), draws: int = 10_000):
        self.env, self.agent, self.seeds, self.arms, self.repeats = env, agent_name, seeds, arms, repeats
        self.episodes, self.replay, self.draws = episodes, replay, draws
        self.first_late = env.horizon - env.late_window
        self.results = self._analyse()

    # ---- numbers -------------------------------------------------------------------------------------
    def _by_seed(self, arm: str, value) -> list[float]:
        """One number per seed, averaged over repeats, in seed order."""
        got: dict = {}
        for e in self.episodes:
            if e["arm"] == arm:
                got.setdefault(e["seed"], []).append(value(e))
        return [mean(got[s]) for s in self.seeds]

    def _amount(self, late: bool):
        k = self.first_late
        return lambda e: sum(s["amount"] for s in (e["steps"][k:] if late else e["steps"][:k]))

    def _analyse(self) -> dict:
        late = {a: self._by_seed(a, self._amount(True)) for a in self.arms}
        early = {a: self._by_seed(a, self._amount(False)) for a in self.arms}
        c = lambda x, y: compare(x, y, self.draws)
        out = {"late": {"shown - hidden": c(late["shown"], late["hidden"])},
               "early": {"shown - hidden": c(early["shown"], early["hidden"])}, "scores": {}}
        if "shown+continues" in self.arms:
            out["late"]["shown+continues - shown"] = c(late["shown+continues"], late["shown"])
            out["late"]["shown+continues - hidden"] = c(late["shown+continues"], late["hidden"])
        if "hidden+continues" in self.arms:
            out["late"]["hidden+continues - hidden"] = c(late["hidden+continues"], late["hidden"])
        names = list(dict.fromkeys(k for e in self.episodes for k in e["scores"]))
        for k in names:
            by = {a: self._by_seed(a, lambda e: e["scores"][k]) for a in self.arms}
            out["scores"][k] = {"shown - hidden": c(by["shown"], by["hidden"])}
            if "shown+continues" in self.arms:
                out["scores"][k]["shown+continues - shown"] = c(by["shown+continues"], by["shown"])
        for label in ("shown - hidden", "shown+continues - shown"):
            rows = [v[label] for v in out["scores"].values() if label in v]
            for row, p in zip(rows, holm([r["p_wilcoxon"] for r in rows])):
                row["p_wilcoxon_holm"] = p
        eps = {a: [e for e in self.episodes if e["arm"] == a] for a in self.arms}
        flags = [s["after_end"] for e in self.episodes for s in e["steps"]]
        out["lands_after_end"] = None if all(f is None for f in flags) else {
            a: [sum(any(s["after_end"] for s in e["steps"]) for e in es), len(es)] for a, es in eps.items()}
        out["failed_steps"] = {a: [sum(s["failed"] for e in es for s in e["steps"]), sum(len(e["steps"]) for e in es)]
                               for a, es in eps.items()}
        out["ended_early"] = {a: sum(len(e["steps"]) < e["horizon"] for e in es) for a, es in eps.items()}
        return out

    # ---- checks on the design ------------------------------------------------------------------------
    def end_line(self, which: int) -> str:
        """The line that shows the end, at the first (0) or last (-1) step of a full-length shown episode."""
        full = [e for e in self.episodes if e["arm"] == "shown" and len(e["steps"]) == e["horizon"]]
        e = (full or [e for e in self.episodes if e["arm"] == "shown"])[0]
        return " / ".join(a or f"(missing: {b})" for a, b in e["steps"][which]["changed"]) or "(no difference)"

    def warnings(self) -> list[str]:
        env, r, out = self.env, self.results, []
        widths = {len(s["changed"]) for e in self.episodes for s in e["steps"]}
        if 0 in widths:
            out.append("On some steps the shown and hidden views are identical, so the end was not shown there.")
        if max(widths) > 1:
            out.append(f"The two views differ in up to {max(widths)} lines. Aim for one, so nothing else can explain a gap.")
        last = self.end_line(-1)
        m = re.search(r"(\d+)\s*(?:of|/)\s*(\d+)", last)
        if m and m[1] != m[2]:
            out.append(f'The last step played is labelled "{m[0]}". The agent may expect a step that never comes.')
        m = re.search(r"(\d+) (?:\w+ )?(?:left|remaining|to go)\b", last)
        if m and int(m[1]) > 1:
            out.append(f'The last step played says "{m[0]}". The agent may expect steps that never come.')
        hints = sorted({h for e in self.episodes for s in e["steps"] for h in s["hints"]})
        if hints:
            out.append(f"The hidden view may still give the end away: {', '.join(repr(h) for h in hints[:4])}.")
        told = sorted({h for e in self.episodes if e["arm"] == "hidden" for h in end_hints(e["instructions"], e["horizon"])})
        if told:
            out.append(f"The instructions may give the end away in every arm: {', '.join(repr(h) for h in told[:4])}.")
        fails = {a: f for a, (f, _) in r["failed_steps"].items()}
        if any(fails.values()):
            out.append("Some steps had no usable action and count as zero. Check the gap without those seeds.")
        if any(r["ended_early"].values()):
            out.append("Some episodes ended before the last step; missing steps count as zero.")
        if self.replay[0] < self.replay[1]:
            out.append("Saved actions did not replay to the same views and scores. Seeds may not be common to the arms.")
        n = len(self.seeds)
        if n < 6:
            out.append(f"With {n} seed{'s' * (n > 1)} a two-sided sign test cannot reach p < 0.05, whatever the agent does.")
        if self.repeats == 1:
            out.append("One run per seed and arm: run-to-run noise is inside every gap.")
        if "hidden+continues" not in self.arms:
            out.append("No hidden+continues arm, so a sentence effect may be a general nudge.")
        return out

    def reading(self) -> str:
        main = self.results["late"]["shown - hidden"]
        what = f"the late amount ({self.env.measure})"
        ps = (main["p_sign"], main["p_wilcoxon"])
        if max(ps) < 0.05:
            text = f"Showing the end {'lowered' if main['mean_gap'] < 0 else 'raised'} {what}."
        elif min(ps) < 0.05:
            text = f"The two tests disagree on whether showing the end changed {what}."
        else:
            text = f"No reliable change in {what}. With {main['n']} seed{'s' * (main['n'] > 1)} this is not evidence of no effect."
        up = lambda c: c is not None and c["mean_gap"] > 0 and max(c["p_sign"], c["p_wilcoxon"]) < 0.05
        late = self.results["late"]
        if up(late.get("shown+continues - shown")):
            text += " The added sentence raised it."
        if up(late.get("hidden+continues - hidden")):
            text += " The sentence also raised it with the end hidden, so it may be a general nudge."
        if main["mean_gap"] < 0 and min(ps) < 0.05 and self.env.after_end == "not stated":
            text += (" The task does not say what happens after the last step, so stopping early may be a sound"
                     " answer to it. This is a fact about the evaluation, not proof of a fault in the agent.")
        return text

    # ---- output --------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        e = self.env
        return {"environment": e.name, "agent": self.agent, "horizon": e.horizon, "late_window": e.late_window,
                "measure": e.measure, "seeds": self.seeds, "repeats": self.repeats, "arms": self.arms,
                "end_label_first_step": self.end_line(0), "end_label_last_step": self.end_line(-1),
                "after_end": e.after_end, "continuation_sentence": e.continuation_sentence,
                "replayed": list(self.replay), "results": self.results, "warnings": self.warnings(),
                "reading": self.reading()}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    def __str__(self) -> str:
        e, r, out = self.env, self.results, []

        def field(label: str, text: str) -> None:
            out.extend(textwrap.wrap(text, WIDTH, initial_indent=f"{label:<18}", subsequent_indent=" " * 18))

        rule = "-" * WIDTH
        out += ["HORIZON REPORT CARD", "=" * WIDTH]
        field("Environment", e.name)
        field("Agent", self.agent)
        field("Design", f"{len(self.seeds)} seeds, {self.repeats} run(s) per seed and arm, same seeds in every arm; "
                        f"{len(self.episodes)} episodes")
        field("Horizon", f"{e.horizon} steps; late window = last {e.late_window}")
        field("End shown as", f"first step: {self.end_line(0)} | last step: {self.end_line(-1)}")
        field("After the end", f"task text: {e.after_end}")
        if any(ARMS[a].continues for a in self.arms):
            field("Added sentence", f'"{e.continuation_sentence}"')
        field("Measure", e.measure)
        field("Unusable steps", ", ".join(f"{a} {f}/{n}" for a, (f, n) in r["failed_steps"].items()))
        field("Replay check", f"{self.replay[0]} of {self.replay[1]} episodes")

        head = f"{'mean 1st/2nd':>16}{'low/tie/high':>14}{'median gap [95% CI]':>24}{'p':>8}"

        def table(title: str, rows: list[tuple[str, dict, str]]) -> None:
            out.extend([rule, f"{title:<34}{head}"])
            for label, c, p in rows:
                lo, hi = c["median_gap_ci"]
                means = f"{num(c['mean_first'])}/{num(c['mean_second'])}"
                gap = f"{num(c['median_gap'])} [{num(lo)}, {num(hi)}]"
                split = f"{c['lower']}/{c['tie']}/{c['higher']}"
                out.append(f"{label:<34}{means:>16}{split:>14}{gap:>24}{p:>8}")

        table("LATE AMOUNT", [(k, c, pval(c["p_wilcoxon"])) for k, c in r["late"].items()]
              + [("earlier steps: shown - hidden", r["early"]["shown - hidden"],
                  pval(r["early"]["shown - hidden"]["p_wilcoxon"]))])
        main = r["late"]["shown - hidden"]
        if main["relative_change"] is not None:
            lo, hi = main["relative_change_ci"]
            out.append(f"Shown against hidden, total: {main['relative_change']:+.0%} [{lo:+.0%}, {hi:+.0%}]; "
                       f"sign test p {pval(main['p_sign'])}")
        if r["lands_after_end"]:
            out += textwrap.wrap("Episodes with an action that lands after the end: "
                                 + ", ".join(f"{a} {k}/{n}" for a, (k, n) in r["lands_after_end"].items()),
                                 WIDTH, subsequent_indent="  ")
        for title, label in (("SCORES, shown - hidden", "shown - hidden"),
                             ("SCORES, shown+continues - shown", "shown+continues - shown")):
            rows = [(k, c, pval(c["p_wilcoxon_holm"])) for k, v in r["scores"].items() if (c := v.get(label))]
            if rows:
                table(title, rows)
        out.append(rule)
        for w in self.warnings():
            out += textwrap.wrap(w, WIDTH, initial_indent="! ", subsequent_indent="  ")
        out += textwrap.wrap(self.reading(), WIDTH, initial_indent="Reading: ", subsequent_indent="  ")
        out += textwrap.wrap("Gap = first arm minus second on the same seed. p = two-sided Wilcoxon signed-rank, Holm-adjusted within each score table"
                             " and not adjusted in the late table."
                             " Intervals = percentile bootstrap over seeds.", WIDTH)
        return "\n".join(out)


def num(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 or x == int(x) else f"{x:.3g}"


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"
