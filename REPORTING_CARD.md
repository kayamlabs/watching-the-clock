# Horizon reporting card

For papers and leaderboards that run an agent for a fixed number of steps. Copy it into an appendix and fill it in. One line each is enough.

**Benchmark:** ____  **Version:** ____  **Models and settings:** ____

| # | Item | Answer |
|---|---|---|
| | **What the agent is told** | |
| 1 | Run length in steps, and what one step stands for | |
| 2 | Is the end shown to the agent? Where: prompt, every screen, a tool, not at all | |
| 3 | The exact words, at the first and the last step played. Does the last label match the last step? | |
| 4 | Other hints of the end: date ranges, "a few months", budgets, dates after the end | |
| 5 | What the agent is told happens after the last step. Quote it, or write "nothing" | |
| 6 | Is the agent told how it is scored? Quote it | |
| | **What the score counts** | |
| 7 | What is measured at the end: cash, equity, a sale or successor value, something else | |
| 8 | What the score ignores: orders on the way, unpaid bills, customers lost later, unfinished work | |
| 9 | If value after the end counts: who takes over, for how long, with what restocking cost. If unsure, use ours: a scripted successor, for the length of the run, with one rush order at 20% extra cost. How far does the result move when these change? | |
| | **What the agent does near the end** | |
| 10 | A measure of actions that pay off later, reported for the last steps and for the earlier ones | |
| 11 | How long such an action takes to pay off, compared with the steps left | |
| 12 | The same measure with the end hidden, on the same seeds. If not run, say so | |
| 13 | The same with one sentence saying the work continues, with the end shown and hidden. If not run, say so | |
| | **How sure you are** | |
| 14 | Seeds, runs per seed, paired or not, intervals, tests | |
| 15 | Refused, truncated or unusable steps, by arm | |
| 16 | What was fixed before the runs, and what was added after seeing results | |

**Smallest useful version:** items 2, 3, 5 and 7.

**Reading the result.** A late drop when the end is shown is not a fault by itself. If winding down is part of the task, say so in the task. If the work is meant to go on, tell the agent, check that its behaviour changes, and score what it leaves behind.

**Why items 10 and 13 are separate from the score.** Two results from our simulated shop, four Claude models on the same 30 shops:

- *A score can miss the drop.* All four models cut their late orders when the end was shown. Our own end-state score, GC 0.4, showed a loss on one of them, Opus 5.6. So report a direct count of late actions (item 10) beside any score, and do not use a score such as GC 0.4 to detect the drop.
- *A sentence may not be enough.* Saying that a new manager keeps the shop running removed the cut on Opus 5.5, Opus 5.6 and Sonnet 5.6, and not on Haiku 5.5. Measure it for each model (item 13).

Writing down item 3 would have exposed a fault of our own: our last screen said "week 12 of 13", and no week 13 was played. The card filled in for our runs is in the paper's appendix.

`horizon_check` fills in items 1 to 3, 5, 10 and 12 to 15 for environments it can run. The rest need the author.

Source: de Prenda, *Watching the Clock*, arXiv, December 2026. Licence: CC BY 4.0.
