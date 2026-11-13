# `beliefwm.reactions`

Beliefs from reactions: a belief map learned from who endorsed what, read from text by a language model, and the measurements of how beliefs move on it.

This package is the work of the `belief-jepa-graph` branch. It does not use the windowed crowds of `beliefwm.train`; its unit is one user's reaction to one tweet.

## What is here

| Module | What it does |
|---|---|
| `tables.py` | Turns a Twitter export into items (tweets with text) and events (a user posted, retweeted, replied to or quoted an item). |
| `belief_map.py` | The encoder. A frozen language model's embedding of a tweet goes through a small network to a point on a 2-D map. Trained as a JEPA over endorsements: one half of a user's retweets predicts the balanced prototype assignment of the other half. No stance label is used. |
| `sampling.py`, `fit.py` | Draw the two halves and train the map. |
| `dynamics.py` | The split of every aggregate shift into selection (who speaks) and conversion (the same people moved), the semivariogram of individual positions, and the Kalman filter of one person. |
| `individual.py` | Predictors of one person's next period (last period, stationary, drifting, pulled to the crowd, population mean), scored above the item-noise floor. |
| `activation.py` | Whether a surge of one region of the map raises its own members' chance of speaking tomorrow beyond the total surge (logistic model, log loss). |
| `composition.py` | Forecasts of tomorrow's make-up of the active crowd: reversion to the mean, and the map's regions each following a count equation. |
| `audience.py` | The audience of a new tweet (mean prior of its retweeters) predicted from its position on the map, its own score, or its author's history. |
| `scoring.py` | Nearest-neighbour readouts of external labels from the map. |

Scripts: `scripts/build_reaction_tables.py`, `scripts/train_belief_map.py`, `scripts/evaluate_reaction_forecasts.py` (composition and audience forecasts against an external item score) and `scripts/measure_belief_dynamics.py` (selection share, semivariogram and the individual predictors on a trained map).

## How to run

```
uv run python scripts/build_reaction_tables.py --tweets datasets/uk_liz_truss/raw/liz.20220601-20221113.jsonl --since 2022-06-01 --until 2022-11-14 --out outputs/reactions/uk_liz_truss
uv run python scripts/train_belief_map.py --tables outputs/reactions/uk_liz_truss --embeddings outputs/reactions/uk_liz_truss/emb_Qwen3-Embedding-0.6B.npy --out outputs/reactions/uk_liz_truss/belief_map
```

The embeddings are one row per item, from `Qwen/Qwen3-Embedding-0.6B` (1024-d, no instruction). They were computed outside this repository, on a machine whose GPUs the project's torch build cannot drive.

## Results so far (2026-11-12)

The numbers come from the exploratory scripts of that night. The two scripts above were then run end to end on both corpora and give the same map quality: kNN R2 0.621 and AUC 0.951 on `uk_liz_truss`, 0.526 and 0.943 on `russophobia` (one seed each). Recomputed with `dynamics.py` on those two maps, selection carries 59% and 80% of the week-to-week variance (64% and 74% on the night's maps; 95% bootstrap intervals over weeks 46–72% and 72–84%), and the semivariogram's slope is 0.28% and -0.04% of the between-user variance per week.

Datasets: `uk_liz_truss` (387,250 items, 1.23M events, 305,965 users) and `russophobia` (252,076 items, 1.76M events, 437,203 users; most retweets come from a crawled list of retweeters without times, stamped with the item's time).

**Map quality.** Users with at least 5 retweets; the map never sees the labels. `kNN R2` is how much of a user's mean LLM stance the 30 nearest users on the map explain; `AUC` separates users of opposing partisan hashtags (hashtag tweets are removed from the encoder's input).

| Method (2-D) | Reads | uk_liz_truss kNN R2 / AUC | russophobia kNN R2 / AUC | Places unseen tweets |
|---|---|---|---|---|
| Belief map (3 seeds) | text + retweets | 0.612 ± 0.003 / 0.953 | 0.500 ± 0.020 / 0.932 | yes |
| PCA of the text embedding | text | 0.245 / 0.896 | 0.107 / 0.621 | yes |
| SVD of the retweet matrix | graph | 0.571 / 0.953 | 0.489 / 0.924 | no |
| InfoVGAE, official code, saved embedding (best of 12 runs) | graph | 0.466 / 0.928 | 0.305 / 0.868 | no |
| InfoVGAE, official code, posterior means (best of 12 runs) | graph | 0.542 / 0.949 | 0.437 / 0.886 | no |

Seen-everything, the map is on par with a plain spectral embedding of the retweet graph and far above text alone. InfoVGAE is the official code (github.com/jinningli/InfoVGAE, commit 514c665: model, trainer and PI controller unchanged) on our endorsement graph, cut to the 7,000 most active users and 5,000 most endorsed items because its decoder is dense; 12 two-dimensional runs per corpus (learning rate 0.1 or 0.01 as in the official configurations, 100 epochs, with or without the authors' own posts, 3 seeds), and the table shows the run that scores best on the evaluation labels, which favours it. The embedding the code saves (one rectified posterior sample) is all zeros for most nodes in 9 of 12 runs on `uk_liz_truss` and 7 of 12 on `russophobia` (median kNN R2 -0.03 on both); the unrectified posterior means do not collapse (median 0.489 / 0.922 and 0.353 / 0.797). Three-dimensional runs, as in the official configurations, are not better (best 0.515 and 0.351 from the means). Our earlier reimplementation behaved the same way (best 0.438 / 0.923 and 0.454 / 0.845). With 8 dimensions the map reaches 0.64 and 0.61–0.65, the graph SVD 0.63 and 0.57.

**Unseen content.** Trained on the past, scored on the next week's new tweets (users read only from that week): 0.39 on average on `uk_liz_truss` and 0.28 on `russophobia`, against 0.53 and 0.44 for the encoder that saw every week. An encoder trained before week 16 and applied to all later weeks drops from 0.62 to 0.38 on `uk_liz_truss`.

**Individuals do not move.** Predicting a user's position next week (error above the item-noise floor, in units of the between-user variance): last week's position 0.118 / 0.282; the stationary Kalman filter 0.030 / 0.180; with fitted drift 0.029 / 0.164; adding a pull toward the crowd or toward what the user replied to changes nothing out of sample; a learned network predictor 0.037 / 0.169. The semivariogram grows by 0.2–0.35% of the between-user variance per week.

**Aggregate shifts are mostly who speaks.** Of the variance of week-to-week changes of the population's mean position on the map's main axis, selection carries 64% (`uk_liz_truss`) and 74% (`russophobia`); about a fifth to a quarter of each week's users were also active the week before. On the LLM stance as the ruler selection carries 44% and 41%: the stance of what the same people retweet moves with the week's agenda.

**What did not work.** Forecasting tomorrow's stance make-up: following individuals beats persistence but not reversion to the mean (share MSE 0.0092 vs 0.0078, 0.0052 vs 0.0049), with or without the map; forecasting each source's amplification and adding up the sources' audiences is worse still (0.0137, 0.0135). At the level of one person, how far today's total activity is above its level predicts whether they speak tomorrow (log-loss 0.1187 to 0.1109 on `uk_liz_truss`), but how far their own region of the map is above its level adds nothing there and 0.2% on `russophobia`: mobilisation is mostly common to all regions. News placed on the map by the same encoder does not tell which region speaks. Text alone predicts only weakly who will retweet a new tweet: the correlation between the predicted and the actual prior stance of its retweeters is 0.34 and 0.44 for the map (R2 -0.31 and 0.08, the level being off after the cut), 0.40 and 0.50 for the tweet's own LLM stance, against 0.85 and 0.90 for the author's history (R2 0.61 and 0.80). An encoder that also reads a learned author embedding reaches 0.71 and 0.75 on new tweets (R2 0.37 and 0.55), but is no better on users and adds nothing for unseen authors. Recomputed with `beliefwm.reactions.activation` (`scripts/measure_belief_dynamics.py`; users with at least 5 retweets, 8 k-means regions of the final map, fitted on the first 60% of days): 0.2953 with history only, 0.2863 with the total surge, 0.2856 with the own-region surge on `uk_liz_truss`; 0.2198, 0.2192 and 0.2187 on `russophobia`. The own-region surge again adds 0.2–0.3%, although the regions here use each user's position over the whole corpus, which favours a region effect. Recomputed with `beliefwm.reactions.composition` and `beliefwm.reactions.audience` (`scripts/evaluate_reaction_forecasts.py`, retweets only, test period = the last 40% of the events, map trained with `--until` at the cut): share error of tomorrow's class make-up is 0.0129 for persistence, 0.0107 for reversion and 0.0127 for the map's regions on `uk_liz_truss`, and 0.0079, 0.0055 and 0.0078 on `russophobia`; the correlation with a new tweet's audience is 0.34 and 0.42 from its position on the map, 0.38 and 0.49 from the tweet's own LLM stance, and 0.84 and 0.90 from its author's earlier audiences (0.35 and 0.43 for the map on those same tweets). A map that was trained on the test period's retweets gives 0.84 and 0.76: it has been told the audiences, so audience prediction must use a map trained on the past.

**Daily periods and a third corpus.** With days instead of weeks, selection carries 67% (95% bootstrap interval 61–73%) on `uk_liz_truss` and 82% (76–88%) on `russophobia`. On `israel_hamas` (English tweets only, 67,320 items, retweets from crawled lists without times), a map trained by the same script gives 84% by week and 77% (70–84%) by day, and a semivariogram slope of 0.23% of the between-user variance per week. The map on `israel_hamas` has no external labels to be scored against yet.

**Individual dynamics recomputed with `individual.py`** (`scripts/measure_belief_dynamics.py` prints them) (main axis of the map, fitted on the first 60% of weeks, error above the noise floor on the rest): last week's position 0.121 / 0.155 / 0.113 on `uk_liz_truss` / `russophobia` / `israel_hamas`; stationary filter 0.031 / 0.091 / 0.045; filter with fitted drift 0.031 / 0.085 / 0.043; stationary plus a pull toward the crowd 0.032 / 0.091 / 0.043. On `russophobia`, 86,567 retweets carry their own time (the rest are stamped with the tweet's time). On those alone (`--timed-only`) selection carries 75% of the week-to-week variance (95% interval 70–81%, 31 week changes; 80% with all retweets), and next week's position is again predicted best by the stationary filter (error above the floor 0.015, against 0.053 for last week's position and 0.016 with drift), though on only 279 test pairs; too few users are active in two weeks for the semivariogram.

A paper draft built from these numbers is in `docs/paper_draft.md`.

## Open

* A predictive model of mobilisation that beats reversion to the mean.
* Fine-tuning the language model end to end. A memory-light version (LoRA on the top 8 layers of Qwen3-Embedding-0.6B, the frozen-embedding map as the teacher of the target half, 4,000 steps) left the seen-everything scores unchanged (0.615 and 0.497) and moved the far-future score on `uk_liz_truss` from 0.38 to 0.41; `russophobia` stayed at 0.43.
* Of the exploratory experiments, only the variants that follow individuals or sources in the composition forecast, and the author-aware encoder, are still outside the repository.
