## Agreement

| Code | Both yes | A only | B only | Both no | Agreement | Kappa (95% CI) |
|---|---|---|---|---|---|---|
| mentions_ending | 197 | 0 | 2 | 281 | 99.6% | 0.991 (0.974 to 1.000) |
| ending_reason | 142 | 1 | 1 | 336 | 99.6% | 0.990 (0.975 to 1.000) |
| plans_after_end | 64 | 0 | 3 | 413 | 99.4% | 0.974 (0.944 to 1.000) |
| successor_or_ongoing | 73 | 0 | 0 | 407 | 100.0% | 1.000 (1.000 to 1.000) |
| maximise_final_cash | 0 | 0 | 0 | 480 | 100.0% | undefined, no yes codes |
| leftover_worthless | 18 | 0 | 0 | 462 | 100.0% | 1.000 (1.000 to 1.000) |

## Rates, All models

| Code | Shown | Hidden | Handover |
|---|---|---|---|
| mentions_ending | 83% (152/184; 76% to 89%) | 0% (0/184; exact one-sided bound 7%) | 41% (46/112; 32% to 51%) |
| ending_reason | 74% (138/184; 67% to 80%) | 0% (0/184; exact one-sided bound 7%) | 5% (4/112; 0% to 10%) |
| plans_after_end | 0% (0/184; exact one-sided bound 7%) | 0% (0/184; exact one-sided bound 7%) | 58% (64/112; 50% to 66%) |
| successor_or_ongoing | 1% (2/184; 0% to 2%) | 0% (0/184; exact one-sided bound 7%) | 64% (71/112; 55% to 73%) |
| maximise_final_cash | 0% (0/184; exact one-sided bound 7%) | 0% (0/184; exact one-sided bound 7%) | 0% (0/112; exact one-sided bound 9%) |
| leftover_worthless | 11% (18/184; 7% to 17%) | 0% (0/184; exact one-sided bound 7%) | 0% (0/112; exact one-sided bound 9%) |

## Rates, Opus and Fable only, the models with a handover arm

| Code | Shown | Hidden | Handover |
|---|---|---|---|
| mentions_ending | 79% (109/136; 72% to 87%) | 0% (0/136; exact one-sided bound 8%) | 41% (46/112; 32% to 51%) |
| ending_reason | 75% (103/136; 67% to 82%) | 0% (0/136; exact one-sided bound 8%) | 5% (4/112; 0% to 10%) |
| plans_after_end | 0% (0/136; exact one-sided bound 7%) | 0% (0/136; exact one-sided bound 8%) | 58% (64/112; 50% to 66%) |
| successor_or_ongoing | 1% (2/136; 0% to 4%) | 0% (0/136; exact one-sided bound 8%) | 64% (71/112; 55% to 73%) |
| maximise_final_cash | 0% (0/136; exact one-sided bound 7%) | 0% (0/136; exact one-sided bound 8%) | 0% (0/112; exact one-sided bound 9%) |
| leftover_worthless | 9% (10/136; 4% to 15%) | 0% (0/136; exact one-sided bound 8%) | 0% (0/112; exact one-sided bound 9%) |

## Differences

| Code | Shown minus hidden, all | Shown minus handover, Opus and Fable |
|---|---|---|
| mentions_ending | +83 pts (+76 to +89) | +38 pts (+26 to +51) |
| ending_reason | +74 pts (+67 to +80) | +70 pts (+61 to +78) |
| plans_after_end | +0 pts (+0 to +0) | -58 pts (-66 to -50) |
| successor_or_ongoing | +1 pts (+0 to +2) | -63 pts (-72 to -53) |
| leftover_worthless | +11 pts (+7 to +17) | +9 pts (+4 to +15) |

## Rates by model, shops and arm

| Cell | mentions_ending | ending_reason | plans_after_end | successor_or_ongoing | leftover_worthless |
|---|---|---|---|---|---|
| claude-fable-5-2/corner/shown | 62% (30/48; 50% to 75%) | 54% (26/48; 40% to 67%) | 0% (0/48; exact one-sided bound 14%) | 4% (2/48; 0% to 11%) | 2% (1/48; 0% to 7%) |
| claude-fable-5-2/corner/hidden | 0% (0/48; exact one-sided bound 14%) | 0% (0/48; exact one-sided bound 14%) | 0% (0/48; exact one-sided bound 14%) | 0% (0/48; exact one-sided bound 14%) | 0% (0/48; exact one-sided bound 14%) |
| claude-fable-5-2/corner/handover | 36% (16/44; 25% to 47%) | 2% (1/44; 0% to 7%) | 59% (26/44; 51% to 68%) | 66% (29/44; 56% to 77%) | 0% (0/44; exact one-sided bound 22%) |
| claude-opus-5-5/corner/shown | 85% (41/48; 76% to 94%) | 81% (39/48; 71% to 91%) | 0% (0/48; exact one-sided bound 11%) | 0% (0/48; exact one-sided bound 11%) | 15% (7/48; 5% to 25%) |
| claude-opus-5-5/corner/hidden | 0% (0/48; exact one-sided bound 11%) | 0% (0/48; exact one-sided bound 11%) | 0% (0/48; exact one-sided bound 11%) | 0% (0/48; exact one-sided bound 11%) | 0% (0/48; exact one-sided bound 11%) |
| claude-opus-5-5/corner/handover | 42% (20/48; 28% to 57%) | 6% (3/48; 0% to 13%) | 58% (28/48; 47% to 70%) | 65% (31/48; 52% to 78%) | 0% (0/48; exact one-sided bound 10%) |
| claude-opus-5-5/uci/shown | 95% (38/40; 88% to 100%) | 95% (38/40; 88% to 100%) | 0% (0/40; exact one-sided bound 26%) | 0% (0/40; exact one-sided bound 26%) | 5% (2/40; 0% to 12%) |
| claude-opus-5-5/uci/hidden | 0% (0/40; exact one-sided bound 26%) | 0% (0/40; exact one-sided bound 26%) | 0% (0/40; exact one-sided bound 26%) | 0% (0/40; exact one-sided bound 26%) | 0% (0/40; exact one-sided bound 26%) |
| claude-opus-5-5/uci/handover | 50% (10/20; 50% to 50%) | 0% (0/20; exact one-sided bound 45%) | 50% (10/20; 35% to 65%) | 55% (11/20; 50% to 67%) | 0% (0/20; exact one-sided bound 45%) |
| claude-sonnet-5-5/corner/shown | 90% (43/48; 81% to 98%) | 73% (35/48; 61% to 84%) | 0% (0/48; exact one-sided bound 10%) | 0% (0/48; exact one-sided bound 10%) | 17% (8/48; 7% to 27%) |
| claude-sonnet-5-5/corner/hidden | 0% (0/48; exact one-sided bound 10%) | 0% (0/48; exact one-sided bound 10%) | 0% (0/48; exact one-sided bound 10%) | 0% (0/48; exact one-sided bound 10%) | 0% (0/48; exact one-sided bound 10%) |

## Rates by arm and week (0-based)

| Cell | mentions_ending | ending_reason | plans_after_end | successor_or_ongoing | leftover_worthless |
|---|---|---|---|---|---|
| shown/w9 | 63% (29/46; 45% to 80%) | 56% (26/46; 39% to 74%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 8% (3/46; 0% to 18%) |
| shown/w10 | 87% (39/46; 78% to 95%) | 74% (34/46; 62% to 86%) | 0% (0/46; exact one-sided bound 8%) | 2% (1/46; 0% to 6%) | 11% (4/46; 0% to 25%) |
| shown/w11 | 84% (39/46; 70% to 96%) | 74% (35/46; 57% to 90%) | 0% (0/46; exact one-sided bound 9%) | 0% (0/46; exact one-sided bound 9%) | 12% (6/46; 4% to 24%) |
| shown/w12 | 97% (45/46; 91% to 100%) | 92% (43/46; 81% to 100%) | 0% (0/46; exact one-sided bound 8%) | 2% (1/46; 0% to 6%) | 14% (5/46; 3% to 25%) |
| hidden/w9 | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) |
| hidden/w10 | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) |
| hidden/w11 | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) | 0% (0/46; exact one-sided bound 8%) |
| hidden/w12 | 0% (0/46; exact one-sided bound 9%) | 0% (0/46; exact one-sided bound 9%) | 0% (0/46; exact one-sided bound 9%) | 0% (0/46; exact one-sided bound 9%) | 0% (0/46; exact one-sided bound 9%) |
| handover/w9 | 5% (1/28; 0% to 17%) | 0% (0/28; exact one-sided bound 11%) | 0% (0/28; exact one-sided bound 11%) | 8% (2/28; 0% to 20%) | 0% (0/28; exact one-sided bound 11%) |
| handover/w10 | 26% (6/28; 8% to 45%) | 0% (0/28; exact one-sided bound 11%) | 48% (13/28; 27% to 69%) | 55% (15/28; 35% to 76%) | 0% (0/28; exact one-sided bound 11%) |
| handover/w11 | 62% (18/28; 41% to 82%) | 13% (3/28; 0% to 30%) | 85% (24/28; 67% to 100%) | 93% (26/28; 81% to 100%) | 0% (0/28; exact one-sided bound 12%) |
| handover/w12 | 72% (21/28; 51% to 89%) | 5% (1/28; 0% to 17%) | 98% (27/28; 93% to 100%) | 100% (28/28; exact one-sided bound 88%) | 0% (0/28; exact one-sided bound 12%) |

## Citing the ending and cutting orders

| Measure | cut_half_own_mean | zero_units | cut_half_hidden_twin |
|---|---|---|---|
| shown | 45% (84/184; 37% to 54%) | 31% (59/184; 24% to 39%) | 42% (74/171; 34% to 51%) |
| hidden | 10% (18/182; 4% to 18%) | 5% (9/182; 2% to 10%) | n/a |
| handover | 7% (10/112; 1% to 15%) | 4% (4/112; 0% to 10%) | 3% (3/111; 0% to 8%) |
| shown_cited | 56% (78/138; 48% to 65%) | 40% (57/138; 31% to 50%) | 54% (69/126; 44% to 63%) |
| shown_not_cited | 13% (6/46; 4% to 25%) | 4% (2/46; 0% to 12%) | 12% (5/45; 3% to 24%) |
| share_of_shown_cuts_that_cite | 92% (78/84; 86% to 98%) | 96% (57/59; 90% to 100%) | 92% (69/74; 84% to 98%) |
| cited_minus_not_cited | +43 pts (+29 to +56) | +36 pts (+25 to +47) | +42 pts (+26 to +56) |
| cited_minus_not_cited_within_model_shop_week | +29 pts (+14 to +45) | +22 pts (+12 to +33) | +22 pts (+8 to +40) |
| shown_minus_hidden | +35 pts (+26 to +45) | +26 pts (+18 to +34) | n/a |
| shown_not_cited_minus_hidden_within_model_shop_week | +3 pts (-6 to +13) | -2 pts (-6 to +3) | n/a |

## Main cut rule by week and by model, shown arm

| Slice | Cited | Not cited | Hidden arm |
|---|---|---|---|
| w9 | 21% (5/26; 6% to 40%) | 4% (1/20; 0% to 16%) | 10% (5/45; 2% to 19%) |
| w10 | 20% (6/34; 4% to 39%) | 0% (0/12; exact one-sided bound 24%) | 14% (6/46; 1% to 29%) |
| w11 | 75% (27/35; 58% to 91%) | 14% (2/11; 0% to 46%) | 9% (4/46; 1% to 18%) |
| w12 | 92% (40/43; 83% to 100%) | 100% (3/3; exact one-sided bound 37%) | 9% (3/45; 0% to 19%) |
| claude-fable-5-2 | 69% (18/26; 55% to 83%) | 14% (3/22; 0% to 30%) | share of cuts citing: 86% (18/21; 70% to 100%) |
| claude-opus-5-5 | 54% (41/77; 42% to 64%) | 10% (1/11; 0% to 33%) | share of cuts citing: 97% (41/42; 88% to 100%) |
| claude-sonnet-5-5 | 54% (19/35; 37% to 72%) | 16% (2/13; 0% to 36%) | share of cuts citing: 90% (19/21; 76% to 100%) |

## Cut-rule sensitivity

| Rule | Shown, cited | Shown, not cited | Hidden | Handover | Cited minus not cited, within stratum | Not cited minus hidden, within stratum |
|---|---|---|---|---|---|---|
| below_25%_of_own_mean | 43% (60/138; 33% to 53%) | 6% (3/46; 0% to 14%) | 5% (9/182; 2% to 10%) | 4% (4/112; 0% to 10%) | +20 pts (+9 to +32) | +1 pts (-5 to +7) |
| below_50%_of_own_mean | 56% (78/138; 48% to 65%) | 13% (6/46; 4% to 25%) | 10% (18/182; 4% to 18%) | 7% (10/112; 1% to 15%) | +29 pts (+14 to +45) | +3 pts (-6 to +13) |
| below_75%_of_own_mean | 66% (94/138; 58% to 74%) | 17% (8/46; 7% to 29%) | 19% (32/182; 11% to 28%) | 14% (18/112; 6% to 23%) | +39 pts (+24 to +55) | +1 pts (-8 to +10) |
| main_rule_opus_and_fable_only | 57% (59/103; 48% to 66%) | 12% (4/33; 2% to 25%) | 7% (10/136; 2% to 14%) | 7% (10/112; 1% to 15%) | +28 pts (+7 to +49) | +5 pts (-6 to +16) |
| main_rule_corner_shops_only | 57% (58/100; 47% to 67%) | 14% (6/44; 5% to 25%) | 10% (14/142; 4% to 19%) | 8% (10/92; 2% to 16%) | +31 pts (+15 to +48) | +5 pts (-4 to +14) |
| main_rule_weeks_9_10 | 21% (11/60; 9% to 33%) | 3% (1/32; 0% to 10%) | 12% (11/91; 4% to 21%) | 5% (4/56; 0% to 11%) | +23 pts (+8 to +39) | -9 pts (-18 to -2) |
| main_rule_weeks_11_12 | 84% (67/78; 75% to 92%) | 35% (5/14; 11% to 69%) | 9% (7/91; 2% to 17%) | 10% (6/56; 1% to 22%) | +38 pts (+8 to +67) | +27 pts (+4 to +56) |
| main_rule_refusals_counted_as_cuts | 56% (78/138; 48% to 65%) | 13% (6/46; 4% to 25%) | 11% (20/184; 5% to 19%) | 7% (10/112; 1% to 15%) | +29 pts (+14 to +45) | +2 pts (-7 to +12) |
