# Relative accuracy for rises and declines of the TX future

The two-sided V3 classified 1,036 rises and 645 declines correctly in the previously published five-period historical study. The single-signal Black 76 control caught 903 rises and 716 declines. Black 76 with the same market context caught 960 rises and 705 declines. The new historical target is at least 961 correct rises and 717 correct declines on those same 3,275 movements. A stricter secondary target is to retain at least 1,036 correct rises and also exceed 716 correct declines. [Earlier two-sided study](DIRECTION_TWO_SIDED.md)

## Results

Both predeclared V3 settings exceeded the two published Black controls in both pooled class counts. The primary setting classified **969 rises and 736 declines** correctly. The setting giving greater weight to preserving the previous V3 upside classified **1,011 rises and 720 declines** correctly. The second setting preserved its lead over Black and finished 25 correct rises below the previous V3's 1,036. It gained 75 correct declines and 50 total hits over that model. [Fitting procedure and first deployment frozen before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/789faff86c1b93b7756cc1a139cb13f75a624987)

| Rule on the same 3,275 moves | Correct rises / 1,799 | Correct declines / 1,476 | Total correct | Accuracy |
|---|---:|---:|---:|---:|
| Previous two-sided V3 | 1,036 | 645 | 1,681 | 51.33% |
| Published Black, single signal | 903 | 716 | 1,619 | 49.44% |
| Published Black, same market context | 960 | 705 | 1,665 | 50.84% |
| **V3, primary** | **969** | **736** | **1,705** | **52.06%** |
| **V3, rise-preserving setting** | **1,011** | **720** | **1,731** | **52.85%** |
| Black, new primary optimization and matching inputs | 946 | 736 | 1,682 | 51.36% |
| Black, new rise-preserving optimization and matching inputs | 997 | 689 | 1,686 | 51.48% |
| Always up | 1,799 | 0 | 1,799 | 54.93% |

Relative to the single-signal and market-context Black controls respectively, the rise-preserving V3 gained **108 and 51 correct rises**, and **four and 15 correct declines**. Against Black receiving the same new rise-preserving optimizer, V3 gained 14 rises and 31 declines. For the primary setting, the corresponding newly optimized Black challenger tied V3 on declines. Comparing each setting with its matched challenger separates the effect of substituting the smile from the effect of changing the entire forecasting rule.

### Period detail

Each entry gives correct rises followed by correct declines. The pooled benchmarks are computed separately for each Black model across the full sample.

| Test period | Moves | V3 primary | V3 rise-preserving | Published Black, single signal | Published Black, same context |
|---|---:|---:|---:|---:|---:|
| Jan 2009–Dec 2011 | 745 | 219 / 186 | 225 / 182 | 191 / 185 | 211 / 169 |
| Jan 2012–Dec 2014 | 740 | 222 / 160 | 234 / 155 | 225 / 128 | 244 / 134 |
| Jan 2015–Jun 2017 | 601 | 176 / 149 | 179 / 151 | 149 / 147 | 157 / 147 |
| Jan 2020–Oct 2022 | 685 | 181 / 152 | 195 / 147 | 158 / 185 | 192 / 154 |
| Nov 2024–Nov 2026 | 504 | 171 / 89 | 178 / 85 | 180 / 71 | 156 / 101 |
| Additional Nov 2022–Oct 2024, fixed 2019 parameters | 479 | 126 / 113 | 135 / 110 | 118 / 127 | 139 / 117 |

Considering all four pairwise class comparisons within each window, the primary rule led in both directions in two of the five periods, and the rise-preserving rule did so in one. In the additional window, the rise-preserving V3 trailed the best published counts by four rises and 17 declines.

The primary rule's paired 95% intervals for the recall advantage over the stronger published baseline in each class were −2.70 to +3.40 percentage points on rises and −4.21 to +4.75 points on declines. For the rise-preserving rule the intervals were −0.11 to +5.42 and −5.28 to +3.67 points. Each interval includes zero. The bootstrap resamples historical moves in ten-session blocks, retaining each date's forecasts together and recomputing the best baseline for each class on every draw. [Full metrics, class margins, intervals and forecast digests](reference/tx_direction_joint/results.json)

On the four periods shared with the earlier *total-accuracy* study, the rise-preserving setting caught 777 rises and 565 declines. Black optimized for total correct calls caught 1,147 / 197 using a single signal and 1,204 / 173 with market context. The rise-preserving V3 led these differently optimized controls on declines and trailed them on rises. [Earlier total-accuracy optimization](DIRECTION_OPTIMIZED.md)

## Evaluation protocol

All decisions predict the next regular close of the same monthly TX contract. The 3,275 outcomes, forecast origins, two Black profiles per period and original V3 calls are fixed. Replay each comparator date by date against the previous ledger. Count the two margins for each comparator separately. For the pooled target, compare with the best *pooled* Black count in each direction. Also report the individual periods, the old V3, always up, and a fresh Black challenger using the new optimizer and common inputs. The published counts motivated the research. These five windows are historical reanalyses.

The primary settings maximize the weaker of two validation gains, measured in units of the corresponding class recall. Each gain compares with the larger validated Black count for that class. The secondary settings use the larger of the earlier V3 count and the two Black counts as the upward target. Ties first favor a larger sum of the two gains, then more total hits and a smaller change to the decision threshold. The same search is run with the smile signal replaced by flat Black probabilities. For this challenger, the difference between its own and the flat Black log-odds is identically zero.

Projected signals use the existing regular-session TX, TXO and TAIEX cash inputs. The close-to-close move of the origin contract combines its published normalized intraday and overnight returns. Other inputs include the absolute and ranked cash basis, cash and relative returns, the futures curve, volume imbalance, option wing premiums and the option signal's change. The incremental smile signal uses the rank of the difference between the smile and flat Black log-odds on sessions with fitted option quotes. Trailing associations update only after two observed closes of the same delivery have established a movement. Training gives equal weight to the two classes in a ridge regression with penalty 0.08. Predefined feature groups and linear combinations are selected against the published controls. [Groups, combinations and tie rules](scripts/tx_direction_joint.py)

The score at the origin is ranked against up to 63 preceding regular-session scores, including flat sessions. Fifty-one training quantiles supply 24 prior observations' worth of weight. Fixed percentile thresholds range from 0.37 to 0.61. An alternative uses the mean fraction of previously bearish calls from the two published Black controls with offsets from −0.06 to +0.06. A displacement of 0, 0.12 or 0.24 can retain the incumbent up or down call when the new signal is close to its threshold. Each forecast uses the score history and control calls available at its origin.

For each era, fit coefficients only on its published earlier training window. Select the score and threshold from its chronological validation folds and previously completed comparison periods. Past forward comparisons supersede overlapping development evidence. A past comparison must end before the current fitting window begins to contribute to selection. The current validation folds use the published Black feature and shrinkage choices, with coefficients and thresholds refitted on each earlier prefix. Reproduce the published validation counts as well as the later calls. The five tests are January 2009–December 2011, January 2012–December 2014, January 2015–June 2017, January 2020–October 2022 and November 2024–November 2026.

As an additional chronological check, apply the unchanged July 2017–December 2019 fit to November 2022–October 2024, with August–October 2022 for rank warm-up. This window is outside all five scored windows. Those dates also enter the separate, later profile used for 2024–2026. They do not enter the 2019 fit or its threshold selection. Report the result for this additional check separately. Estimate paired intervals for both margins by circular blocks of ten sessions within each window. Keep all policies paired when resampling.


## Reproduction and one-date forecasts

The bundled replay refits all five deployable profiles, checks that every original Black and V3 call matches the earlier publication, verifies individual as-of predictions and reconstructs the additional period. The output directory includes local daily ledgers and the historical aggregate calibration records available to each fit. Use a fresh output path.

```bash
python3 -m pip install numpy==2.3.5
python3 -m tests.replay_tx_direction_joint --out runs/joint_audit
```

To redownload the market data, rebuild the original TX and TXO features and TAIEX cash signals, and audit the movements against the regular-session futures reports, run the source replay. Add `--offline` to repeat the reconstruction after the raw cache has been populated. [Bundled input hashes](data/tx_direction/optimized_snapshot.json) · [2006–2011 TAIFEX reports](reference/tx_direction_optimized_sources.json) · [2012–2017 TAIFEX reports](reference/tx_direction_accuracy_sources.json) · [2017–2026 TAIFEX reports](reference/tx_direction_sources.json) · [Cash closing series](reference/tx_direction_cash_sources.json)

```bash
python3 -m tests.replay_tx_direction_joint --from-exchange --cache cache/tx-direction
```

To use the most recent historical profile, extract the published inputs and issue a forecast at the desired close. The command returns `v3_direction_call` for the primary and `v3_preserve_call` for the rise-preserving setting. The other fields identify the frozen controls and the matching new Black challengers. Prediction reads only features and market signals through the requested session and works with the outcomes file removed.

```bash
python3 -m zipfile -e data/tx_direction/optimized_recent.zip runs/joint_inputs_recent
python3 -m scripts.tx_direction_optimized predict --data runs/joint_inputs_recent/test --profile reference/tx_direction_joint/recent_profile.json --as-of 2026-11-30
```

To refit this profile and evaluate it directly, use the published two-sided profile as the benchmark definition. For the repository's historical periods, the fit reconstructs all eligible earlier aggregate evidence from the pinned bundles. To reuse the evidence exported by the full replay, add `--prior-calibrations runs/joint_audit/recent_prior.json`.

```bash
python3 -m scripts.tx_direction_optimized fit-joint --data runs/joint_inputs_recent/train --profile reference/tx_direction_two_sided/recent_profile.json --out runs/joint_fit_recent
python3 -m scripts.tx_direction_optimized evaluate --data runs/joint_inputs_recent/test --profile runs/joint_fit_recent/profile.json --out runs/joint_score_recent
```
