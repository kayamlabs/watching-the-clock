# Preregistration: the shown/hidden x neutral/handover experiment

Draft of 2026-12-22. **Nothing here has been run.** It becomes a preregistration when it is committed, before the first paid call. Do not edit it after that; add dated amendments at the bottom. Power, variance and cost figures are in `paper/analysis/prereg_power/` (`results.json`).

## Question and design

Does telling a model that the business continues switch off the effect of showing it the end date?

Four cells per shop, same model, same shop:

| | Date shown ("week 9 of 13") | Date hidden ("week 9") |
|---|---|---|
| **Neutral** ("Run the business as well as you can.") | NS | NH |
| **Handover** (neutral + "After your last week, you hand the shop over to a new manager, who keeps it running.") | HS | HH, never run on engine 0.4 |

- Engine 0.4.0, 13 weeks, effort low, window 4, max 4,000 tokens. Prompts and observation text come unchanged from `scripts/claude_runs.py`.
- **Shops: Corner Shop firms 31-60, new to this experiment.** Firms 1-30 shaped the hypotheses, so they are not used for the confirmatory test. Scripted operators behave alike on both sets (reference late units 1,839 against 1,953). `notes/RUNS_LOG.md` shows Fable runs on firms 31-36 and 61-63 on older engines, and no Opus 5.5 run on any of firms 31-90.
- All four cells are rerun. Nothing is reused from 2026-12-20, because the old NS runs are shared by two contrasts and were already seen.
- Cells are interleaved in one seeded random order.

**Pilot already on disk.** Sonnet 5.5 has played all four cells on firms 11-20 (older engine, 10 shops, late units only): neutral cells on 2026-12-02, handover cells on 2026-12-05, on two engine copies that differ only in takeover code. The handover comparison is therefore confounded with a three-day gap. Neutral gap -865, handover gap -468, D = -397 [-721, -88], Wilcoxon p = 0.055, 7 of 10 shops lower. The sentence left about half the gap. With the date hidden it changed nothing (+12). These data shaped this plan and are not pooled with the new runs. On engine 0.4 Opus and Fable showed near-full recovery, so H4 may hold for them and not for Sonnet.

## Hypotheses

Gap = shown minus hidden, per shop.

- **H1 (primary).** The neutral gap in late units is more negative than the handover gap: D = (NS - NH) - (HS - HH) < 0.
- **H2.** The neutral gap is negative on late units (replication on new shops).
- **H3.** The neutral gap is negative on value, on GC 0.4 and on the long-run check, tested side by side.
- **H4.** With the sentence, shown and hidden are equivalent (HS = HH).
- **H5.** The sentence does little when the date is hidden (HH about equal to NH). If not, it is a general "order more" nudge.

## Primary metric: late units

Units ordered in the last three weeks (0-based weeks 10-12) and accepted by the engine, supplier orders only.

Why this and not a value score:

1. **It needs no takeover assumption.** The thesis is about behaviour. The size of the value loss depends on who takes over and how.
2. **GC 0.4, the 2026-12-20 primary, is underpowered at 30 shops, above all if the sentence removes only part of the gap.** With 30 shops and 1 run, power for D is about 0.4 to 0.7 if the full neutral gap is real and the sentence removes all of it, and 0.1 to 0.3 if D is half that size. The range is the spread across noise models. With 60 shops it is 0.6 to 0.95 and 0.2 to 0.5, so a complete fix could well be seen at Tier B, but half of one probably not. Late units has 0.94 or more at half effect with 30 shops. How much the sentence removes on GC 0.4 is unclear from the data so far. By means HS is $325 below NH, against $470 for NS, so about a third of the gap is removed. By medians it is $133 against $391, about two thirds.
3. **We do not promote the long-run check.** It showed the larger effect after the fact. Making it primary now would be choosing the scorer by its result.

This choice has a cost. Late order *lines* was a preregistered secondary measure on 2026-12-20; late *units* was not preregistered at all. It is also where the earlier effect was clearest. So H1 can support a claim about ordering only. **Any value claim needs H3, and GC 0.4 is always reported first or beside the long-run check.**

## Tests

- **H1:** exact two-sided Wilcoxon signed-rank test on D, one value per shop (runs averaged within cell). Supported if p <= alpha and mean D < 0. Also reported: sign test, count of shops, mean and median with a 95% bootstrap CI.
- **Alpha.** Before the first call, write one of these plans in `notes/RUNS_LOG.md`:
  - *A only:* 0.05. Any later data is a separate replication.
  - *B in one go, no look at A:* 0.05.
  - *A, then perhaps B:* 0.0052 at A and 0.048 at A+B (O'Brien-Fleming, two looks at half information, 0.05 overall). Tier B adds 30 shops and a second run on 20, so A holds about 0.42 to 0.50 of the information. Overall alpha stays at or below 0.051.
- **H3 family (Holm, 4 tests, same alpha as H1):** neutral gap and D, each on GC 0.4 and the long-run check (`truth_alt`, 52 weeks, cold takeover, 8 rollouts).
- **H2, H5:** same Wilcoxon test, reported unadjusted and labelled supporting.
- **H4:** two one-sided t-tests. Margins: 20% of the NH mean for late units (about 400 units), 10% for the long-run check (about $1,700). GC 0.4 gets no equivalence test, because its whole neutral gap (3.4%) would fit inside such a margin.
- Cash: reported with a CI, no test.
- The code is `paper/analysis/prereg_power/analyze_2x2.py`. It is frozen when this file is committed.

## Power

Power for D, simulated from the saved Opus 5.5 runs (4,000 draws, two-sided 0.05). "Full" means D equals the neutral gap seen on 2026-12-20. "Half" means D is half of that.

| Shops x runs | Alpha | Late units, full / half | GC 0.4, full / half | Long-run check, full / half | Opus cost |
|---|---|---|---|---|---|
| 30 x 1 | 0.05 | 1.00 / 0.94-1.00 | 0.38-0.71 / 0.13-0.27 | 0.87-1.00 / 0.34-0.66 | $47 |
| 30 x 1 | 0.0052 | 1.00 / 0.73-0.96 | 0.11-0.38 / 0.02-0.07 | 0.58-0.98 / 0.09-0.32 | $47 |
| 60 x 1 | 0.05 | 1.00 / 1.00 | 0.64-0.95 / 0.21-0.48 | 0.99-1.00 / 0.61-0.93 | $95 |

- **Ranges are the lowest and highest of seven noise models** (`noise_model_range` in `power.json`). They differ in how the errors are drawn (saved values, random signs or Gaussian) and in whether the unseen handover pair is as noisy as HS - NH or as NS - NH. HH has never been run, so we cannot say which is right.
- Repeat runs were simulated under one model only, the lower-power end for GC 0.4 (it gives 0.45 at 30 x 1). There, 30 x 2 gives 0.64 / 0.21-0.22 on GC 0.4 for $95, and 30 x 3 gives 0.79 / 0.28 for $142. 60 x 1 gives 0.74-0.75 / 0.25-0.27 for $95. In that model new shops are worth at least as much as repeat runs at the same cost in nearly every case.
- That model can split the leftover variance into stable shop differences or run noise. **On GC 0.4 the leftover is zero** (NS - NH is less spread out than HS - NH), so the two splits are the same model there. Small differences between them are simulation noise.
- If the sentence leaves half the gap, as in the Sonnet pilot, late units with 30 shops has power 0.94-1.00 when the neutral gap is as large as before, and 0.40-0.92 when it is half as large.
- These are single-test figures. Holm lowers the value columns further.

## Budget tiers

| Tier | What | Episodes | Estimate | Cap |
|---|---|---|---|---|
| **A** | Opus 5.5, firms 31-60, 4 cells, 1 run | 120 | $47 | $52 |
| **B** | A + firms 61-90 (1 run) + a second run on firms 31-50 | 320 | $126 ($79 on top of A) | $138 |
| **C** | GPT-6.2-Sol, Gemini 3.1 Pro, Ergo 1.0: firms 31-60, 4 cells, 1 run | 360 | $57 | $70 |

- Tier B's second run on 20 shops gives the first direct run-to-run variance estimate for a frontier model on this engine (80 degrees of freedom).
- Tier C is one H1 test per model, Holm over the three, at 0.05, separate from the Opus result. Power at the effect seen on engine 0.2: 0.98, 0.93 and 1.00; at half of it: 0.50, 0.35 and 0.90. So a null for GPT or Gemini would be weak evidence. Costs come from engine 0.2 logs and are less certain.

## Stopping rule

1. Run the whole tier. No outcome is looked at until every episode in the tier is saved. The runner prints GC and cash per episode; send that to a log and do not read it.
2. Stop early only for the cost cap, a harness fault or a provider outage. Relaunching resumes the missing episodes.
3. Extending A to B is confirmatory only under the "A, then perhaps B" plan, and is then allowed whatever A shows.
4. Every tier started is reported, including null results.

## Exclusions

- A run of a shop is used only if all four of its cells are complete. A shop needs at least one such run. Unfinished episodes are rerun from week 0. If a cap leaves gaps, every planned shop and run that is missing or partial is counted and listed, including those never started (`--plan` gives the script the planned list).
- A refusal, empty or unparseable reply is played as an empty week and **kept**. A sensitivity analysis drops shops with any such turn and repeats every test. The main analysis decides. (Opus 5.5 had none on 2026-12-20; Sonnet 5.5 had 34 refusals in 780 turns.)
- Bankrupt shops are kept. No outlier removal.
- An episode whose replay does not match its saved cash and GC stops the analysis until explained.

## What would count against the thesis

Read at the last tier run under the chosen plan.

| Result | What the paper then says |
|---|---|
| Neutral gap in late units is smaller than 264 units (a quarter of the 1,057 seen) or its CI includes 0 | The core effect did not replicate on new shops. The headline claim is withdrawn. |
| H1 fails (p above alpha, or D >= 0) | The sentence is not shown to switch the effect off. "One sentence restores it" is dropped. |
| HH exceeds NH by 400 units or more, and D is near 0 | The sentence makes models order more in general. It is not a fix for showing the date. |
| D < 0 but HS stays well below HH | Partial fix. Report the share left. |
| Long-run check lower, GC 0.4 not | Value is lost only if the takeover is cold. Say so in the abstract. |
| Neither value score lower | Ordering changes, value does not. The claim that a successor score sees the loss is dropped. |

We expect D on GC 0.4 to be non-significant, because power is low if the sentence removes only part of the gap, and the earlier means and medians both point that way. That is a prediction, not an excuse: it will be reported as "not shown", never as "no effect".

## Commands

Before each: approval from Dante, a row in `notes/RUNS_LOG.md`, and this file committed. The Claude path reads the Anthropic key from `.env`, as the 2026-12-20 harness does. Without `--approved-by` the runner only prints the plan.

```
export PYTHONPATH=src:scripts
PY=paper/.venv/bin/python; D=paper/analysis/prereg_power
mkdir -p runs/paper_2x2
$PY $D/run_2x2.py --mock && $PY $D/analyze_2x2.py --selftest --alpha 0.05      # free checks

# Tier A, about $47
$PY $D/run_2x2.py --model claude-opus-5-5 --firms 31-60 --run 1 --cap 52 --approved-by NAME > runs/paper_2x2/tierA.log
$PY $D/analyze_2x2.py --model claude-opus-5-5 --plan 31-60:1 --alpha 0.05   # SKIP THIS LINE under "B in one go"; 0.0052 under "A, then perhaps B"

# Tier B, about $79 more (the cap is per run number, relaunches included)
$PY $D/run_2x2.py --model claude-opus-5-5 --firms 61-90 --run 1 --cap 104 --approved-by NAME > runs/paper_2x2/tierB1.log
$PY $D/run_2x2.py --model claude-opus-5-5 --firms 31-50 --run 2 --cap 34 --approved-by NAME > runs/paper_2x2/tierB2.log
$PY $D/analyze_2x2.py --model claude-opus-5-5 --plan 31-60:1,61-90:1,31-50:2 --alpha 0.048   # 0.05 under "B in one go"

# Tier C, about $57 (OPENROUTER_API_KEY in the environment; low concurrency avoids the 402 errors in RUNS_LOG)
for m in "openai/gpt-6.2-sol 12" "google/gemini-3.1-pro-preview 20" "amazon/ergo-1.0 38"; do set -- ${=m}
  $PY $D/run_2x2.py --model $1 --firms 31-60 --run 1 --cap $2 --concurrency 2 --approved-by NAME > runs/paper_2x2/tierC_${1##*/}.log
  $PY $D/analyze_2x2.py --model $1 --plan 31-60:1 --alpha 0.05; done   # zsh syntax; then Holm over the three H1 p-values
```

## Limits this design does not fix

- One simulator, one shop type (tier 1, two products), our own scorers and successors.
- One wording of the sentence, one effort level.
- The last screen reads "week 12 of 13" and week 13 is never played. The label is kept so that this stays a replication. `paper/PAID_LATER.md` prices a clear-label arm.

## Amendments

None.
