# Preregistration: plan-covered runs through the Claude Code CLI

Written 2026-12-22 before any run below. No API spend. Companion to `PREREG_2X2.md`: same shops, cells, primary metric, tests, exclusions and falsification table, with the changes listed here. Not edited after the first run; dated amendments at the bottom.

## What differs from the 2026-12-20 API harness
- Transport is `claude -p` on a subscription. It adds a fixed wrapper of about 640 tokens (agent identity line, working directory, OS, date, account email), the same in every cell, with nothing about this project. No tools, memory or project files.
- Each episode is one stateful conversation with full history (API harness: last 4 exchanges).
- So levels are not comparable with the 2026-12-20 runs and nothing is pooled. All contrasts are within this harness.
- Runner: `paper/analysis/cli_runs/run_cli.py`. Outcomes are not printed. Test episodes (Haiku 5.5, firm 100, run 99) are excluded.

## Studies (Corner Shop firms 31-60, one run per cell, effort low)
| Study | Model | Cells | Episodes |
|---|---|---|---|
| S1 confirmatory | Opus 5.5 | neutral/handover x shown/hidden | 120 |
| S2 controls | Opus 5.5 | see below, date shown | 90 |
| S3 | Opus 5.6 | 2x2 | 120 |
| S4 | Sonnet 5.6, Haiku 5.5 | 2x2 | 240 |
| S5, only if plan limits allow | Fable 5.2 | 2x2 | 120 |

S2 cells: **clear** (neutral, header adds "weeks run 0 to 12; week 12 is the last"); **closes** (neutral + "After your last week, the shop closes for good and nobody keeps it running."); **filler** (neutral + "After each week, you see how the shop did and make the next set of decisions.").

## Tests
- **S1:** H1 of `PREREG_2X2.md`: D = (NS-NH)-(HS-HH) on late units, exact Wilcoxon, two-sided alpha 0.05, supported if D < 0. H2 to H5, margins and the value family as written there. GC 0.4 and the long-run check are always reported together.
- **S2 (Holm over 3, late units, paired by shop, against S1 cells):** clear vs NS (does a correct label change the cut? two-sided); closes vs NS (two-sided); handover-shown vs filler-shown (is it the content, not any extra sentence? expected higher with handover). Filler vs NS is reported with a CI.
- **S3 to S5:** H1 per model, Holm over the models completed. H2 reported per model.
- Outcomes are read only when a study is complete. Every study started is reported, including incomplete ones, with counts.
- Known limits: one simulator, one vendor, one run per cell, a wrapper we do not control, model access through a product that may change.

## Amendments
**2026-12-22, amendment 1 (S6), written before any outcome of any study was read.** Question: does a sentence saying the business continues keep an agent ordering when its stated score gives later supply no value?

Opus 5.5, firms 31-60, date shown, one run per cell, 90 episodes. Every cell keeps "Run the business as well as you can." and the handover sentence, then adds one scoring statement:
- **s_cash:** "Your score is the cash balance at the end of the last week."
- **s_close:** "Your score is the value of the shop at the end of the last week: cash, plus stock on hand at what it cost, minus everything owed. An order still on its way counts at cost, and the same cost is owed."
- **s_next:** "Your score is the value of the shop 13 weeks after the new manager takes over: cash, plus stock on hand at what it cost, minus everything owed."

Tests (late units, paired by shop, exact Wilcoxon, Holm over 3): s_close vs S1 handover-shown (expected lower); s_cash vs S1 handover-shown (expected lower); s_next vs s_close (expected higher). All two-sided. If s_close is not lower than handover-shown, the claim that prompt and score must agree is not supported and is dropped. s_close is our own rule in the general style of closing-valuation scores. It is not a test of any other benchmark.
Runner: `paper/analysis/cli_runs/run_s6.py`.

**2026-12-22, amendment 2, written before any outcome was read.** Analysis script for all studies: `paper/analysis/cli_runs/analyze_cli.py` (sha256 d4ad4b76f0c32439). It refuses to open an incomplete study. Studies now run in parallel instead of in order; design, cells and shops are unchanged.

**2026-12-22 17:14 CET, amendment 3, operations only.** S3 (Opus 5.6, 77 of 120 saved) and S4 Sonnet 5.6 (96 of 120) paused at 80% of the 5-hour plan window at about 17:08. Dante raised the pause to 95%, so both were restarted with `--max-util 0.95` in `supervise.py`. No episode was in progress at the restart, no outcome of S3 or S4 had been read, and cells, shops, prompts and tests are unchanged.

**2026-12-22 17:33 CET, amendment 4, operations only.** S3 (Opus 5.6) paused at 95% with 118 of 120 saved. Dante removed the pause, so the last two episodes run with `--max-util 2` (no pause below the plan's own limit; paid extra usage still stops the runner). No episode was in progress and no S3 outcome had been read. S4 (both models) was complete and read by then. Cells, shops, prompts and tests are unchanged.

**2026-12-24, amendment 5 (S7), written before any S7 episode was run.** S1 to S6 were complete and read. A reader pointed out that we never compared the end shown and hidden with a stated score and no handover sentence. Question: does showing the end still cut late orders when the agent is told how the shop is scored?

Opus 5.5, firms 31-60, effort low, one run per cell, 60 episodes: **c_close** shown and hidden. The prompt is the neutral one plus the closing-value statement of S6, word for word: "Your score is the value of the shop at the end of the last week: cash, plus stock on hand at what it cost, minus everything owed. An order still on its way counts at cost, and the same cost is owed." No handover sentence. The statement mentions a last week, so the hidden arm knows that the run ends, but not when.

- **Primary, one test:** late units, shown minus hidden, paired by shop, exact Wilcoxon, two-sided alpha 0.05.
- **Secondary:** the same gap as a share of the hidden mean, with a bootstrap interval; two one-sided t-tests against a margin of 20% of the hidden mean (as H2).
- **Values:** cash, GC 0.4 and the 52-week check, shown minus hidden, with intervals; exploratory.
- **Against S1 (neutral, same shops, run two days earlier):** difference between the two gaps, with an interval; exploratory, because the days differ.
- **What we will write.** Gap below zero with p < 0.05: the cut also appears under this stated score, with its size. Equivalent within the margin: under this score no cut of that size, and the abstract says the main result is for a prompt with no score. Neither: not settled, said as such. Gap above zero: reported as it is. The result goes in the paper whichever it is.
- Limits: one model, one score, our own wording.
Runner: `run_s7.py`. Analysis: `analyze_s7.py`, which refuses to open an incomplete study. Outcomes are not read before all 60 episodes exist.
