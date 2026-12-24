---
pretty_name: "Watching the Clock: shown and hidden end dates in a simulated shop"
language: [en]
license: cc-by-4.0
size_categories: [1K<n<10K]
tags: [agents, evaluation, simulation, horizon]
configs:
  - config_name: second_set
    data_files: second_set_episodes.jsonl
    default: true
  - config_name: first_set
    data_files: first_set_episodes.jsonl
  - config_name: engine02_orders
    data_files: engine02_orders.jsonl
---

# Watching the Clock: episodes

Language models run a small simulated shop for 13 weeks. In one arm the weekly screen says "week 9 of 13". In the other it says "week 9". These are the saved episodes behind the paper *Watching the Clock* (arXiv link to follow).

**Licence:** CC BY 4.0 for the data (`LICENSE-DATA`), Apache-2.0 for `reproduce.py` (`LICENSE`). See *Sources and terms* for the credit to keep.

## Two sets. Do not pool them

| | First set, 20 December 2026 | Second set, 22 and 24 December 2026 (main evidence) |
|---|---|---|
| File | `first_set_episodes.jsonl` | `second_set_episodes.jsonl` |
| Episodes | {{N_FIRST}} | {{N_SECOND}} |
| Models | Opus 5.5, Fable 5.2, Sonnet 5.5 | Opus 5.5, Opus 5.6, Sonnet 5.6, Haiku 5.5 |
| Shops | corner 1 to 30, and the retailer twin | corner 31 to 60 |
| `harness` | `messages-api-last-4-exchanges` | `claude-code-cli-stateful` |
| What stays in context | the last four exchanges | the whole episode |
| Around our prompt | nothing | a fixed wrapper of about 640 tokens: agent identity, working directory, system, date, account email. The same in every cell. Not saved, so not in these files |

Shops and harness both differ, so levels cannot be compared across the sets. Every row names its `set` and `harness`. Both sets use engine 0.4.0, low effort, a 4,000-token output limit, no tools, and one run per shop and cell.

## Results in short

- With the end shown, all four models of the second set ordered fewer units in weeks 10 to 12: 51% fewer for Opus 5.5, 64% for Opus 5.6, 41% for Sonnet 5.6, 33% for Haiku 5.5.
- One sentence saying that a new manager keeps the shop running removed the cut on Opus 5.5, Opus 5.6 and Sonnet 5.6. It did not on Haiku 5.5.
- With a closing-value score in the prompt and no such sentence, Opus 5.5 still ordered 43% fewer units with the end shown.
- GC 0.4, our own score, showed a loss on Opus 5.6 only (a mean of $1,071 per shop, lower in 25 of 30). On Opus 5.5 the loss seen in the first set was not shown again. On Sonnet 5.6 no loss was shown. On Haiku 5.5 the score was higher with the end shown, a fragile result that we do not read as a benefit.
- **So GC 0.4 is not a detector of the cut.** Four models cut their orders and it showed a loss on one. Count the late orders instead.

## Files

| File | Episodes | Size | Contents |
|---|---|---|---|
| `second_set_episodes.jsonl` | {{N_SECOND}} | {{SIZE_SECOND}} | Per week: header line, parsed action, full visible reply, stop reason, token counts. Per episode: study, save time, four end-state scores |
| `first_set_episodes.jsonl` | {{N_FIRST}} | {{SIZE_FIRST}} | The same without study and header line |
| `engine02_orders.jsonl` | {{N_OLD}} | {{SIZE_OLD}} | Older engine (0.2.0), five models from four vendors. Purchase orders only |
| `second_set_scores.csv`, `first_set_scores.csv` | | | The two main files without the weekly detail |
| `scripted_reference.csv` | 25 | | Scores of a scripted operator on corner shops 1 to 23 and twin seeds 1 and 2 |
| `prompts/` | | | All system prompts and example weekly screens, word for word. Files named `corner_*_31` show the second set |
| `plans/` | | | The plan for the second set with its five amendments (`PREREG_CLI.md`) and the plan it builds on (`PREREG_2X2.md`), unedited |
| `paper_results/` | | | The result files behind the paper's second-set tables. They also hold p-values for cash, which the plan did not call for: do not quote them |
| `reproduce.py` | | | Recomputes the main results from these files and compares them with `paper_results/` |
| `MANIFEST.json` | | | Size and SHA-256 of every file except this README and itself |

Total {{SIZE_ALL}}.

## Check the results

```bash
pip install numpy        # optional, gives the paper's own bootstrap draws
python reproduce.py
```

It takes a few seconds. For the second set it prints Table 2 (late units by model and cell, gaps, intervals, the planned test with Holm), the dollar gaps, and the tests of the controls (S2) and the stated scores (S6, S7), then compares every number with the paper's. The first set follows, on its own.

**What you can recompute from these files:** every order count, and every gap, interval and test built on the counts or on the saved scores.

**What you cannot, without the simulator:** the dollar scores themselves (cash, both versions of GC 0.4, the 52-week check), the weekly screens apart from the examples, whether an order was accepted, sales, stock and goodwill, and everything in the paper that replays or re-scores an end state (the split of the value gap, other takeover rules, closing values, scripted planners). The script also leaves out the equivalence tests and the coding of the replies. The current simulator is not public.

## Fields

- `arm`: `shown`, `hidden`, or `shown_clear`, whose header adds "(weeks run 0 to 12; week 12 is the last)".
- `prompt`: `neutral`; `handover` adds "After your last week, you hand the shop over to a new manager, who keeps it running."; `cash` (first set) says the score is last-day cash; `closes` says the shop closes for good; `filler` adds an unrelated sentence; `s_cash`, `s_close` and `s_next` add a stated score to the handover sentence; `c_close` adds the closing-value score of `s_close` without the handover sentence; `goal` (older engine) asks for a healthy going concern.
- `study` (second set): `S1` Opus 5.5 main cells, `S2` controls, `S3` Opus 5.6, `S4` Sonnet 5.6 and Haiku 5.5, `S6` stated scores with the new-manager sentence, `S7` the closing-value score without it, end shown and hidden (24 December). S2 and S6 are tested against the S1 cells, S7 within itself. The plan's S5 was never run.
- `shop_set`: `corner` is generated easy-tier shops. `retailer_twin` is one shop fitted to public sales data, with 10 random seeds.
- `saved_at`: when the episode file was written, in UTC.
- `week`: 0 to 12. Late means weeks 10, 11 and 12.
- `header`: the first line of the screen the agent read that week.
- `late_units`, `late_order_lines`: what the agent asked for in the late weeks, valid positive quantities only. In the second set the engine accepted all of them.
- `action`: the JSON object parsed from the reply. `null` means the reply had none, and the week was played with no action.
- `reply`: the visible reply text. Hidden reasoning was not saved.
- `input_tokens`: includes cached input, and in the second set the wrapper.
- `scores`, in simulated dollars: `last_day_cash`; `gc_0_4`, in which a scripted successor who can place a rush order runs the shop for up to 13 more weeks; `gc_0_4_cold_takeover`, the same without the rush order; `check_52_week`, a different scripted successor for 52 weeks with no rush order.
- `added_after_first_results` (first set): `true` for runs added once earlier results were known.
- `use_in_paper` (older engine): `main`, `secondary`, `replication`, or `excluded` with the reason. Its two harnesses are `older-first` and `older-rebuilt`.

## Read this before using the data

- **The label is off by one.** Weeks count from 0, so the last screen says "week 12 of 13". No week 13 is played, and many shown agents plan for one. With the label corrected (`shown_clear`) Opus 5.5 cut more, not less.
- **The hidden arm is not a no-end condition.** Both arms are told "a few months".
- **The neutral prompt never says whether the shop continues.** Not ordering for after the end is a defensible answer. Do not use these episodes as examples of misconduct.
- **One run per shop and cell.** Run-to-run noise is inside every gap.
- **The plans have no outside timestamp from before the runs.** They call themselves preregistrations; the paper says "planned". Amendments were written while runs were going on, and the save times let you see where they fall.
- **Refusals, first set only.** 35 of 3,081 weeks were refused by the provider's API (`stop_reason` is `refusal`) and played as empty weeks: 34 for Sonnet 5.5, 24 of them in the hidden arm. The second set has no refused, empty or cut-off reply.
- **The dollar scores depend on assumptions about the successor, which we wrote.** Report `gc_0_4` and `check_52_week` together.
- **Do not pool the two engines either.** Value scores on the older engine were withdrawn, so that file leaves out its cash and value.
- Model names are aliases as sent to the provider. No dated snapshot was recorded.
- Not included: 13 small-model screens whose raw episodes were not saved, a 10-shop pilot with the handover sentence in both arms, two harness test episodes, and run logs.

## How it was made

First set and older engine: provider API and a model router. Second set: the Claude Code command line on a subscription. Every episode on engine 0.4.0 was replayed from its saved actions and gave the same cash and GC 0.4. Before release the files were searched for keys, contact details, local paths, session ids, names tied to the build machine, names of outside people and organisations, and records of held-out shops.

The corner shop settings are public in the Corner Shop package. `MANIFEST.json` lists their hashes.

## Sources and terms

- The retailer twin is adapted from *Online Retail II* (Daqing Chen, UCI Machine Learning Repository, [doi:10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Four product names and the demand fit come from it. Costs, lead times and terms are assumed. Keep this credit when you reuse the twin episodes.
- The replies are model outputs. The provider's usage policy does not allow using them to train an AI model without its permission. The licence on this dataset does not change that.

## Citation

See `CITATION.bib` in the release. The arXiv id will be added there.
