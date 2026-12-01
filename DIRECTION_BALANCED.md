# V3 directional forecasts with equal weight for rises and falls

V3 issues one up or down call after each regular-session report becomes available. The target is the change in the last trade of the **same monthly TX contract** by the next regular-session close. The original directional regression called only two declines in 504 sessions and missed both. The follow-up model gives rises and declines equal weight during fitting. Its primary metric is balanced accuracy, the mean of the fractions of actual rises and declines called correctly. [Initial directional results](DIRECTION.md)

## Test results

The subsequent accuracy optimization uses the calibrated Black 76 forecasts below as its fixed comparator and adds a separate January 2015–June 2017 test. [V3 optimization for correct next-session calls](DIRECTION_ACCURACY.md)

| Sample | Rule | Correct / total | Accuracy | Up recall | Down recall | Balanced accuracy | Brier score |
|---|---|---:|---:|---:|---:|---:|---:|
| Jan 2020–Oct 2022 | **V3 equal-class forecast** | **356 / 685** | **51.97%** | 52.12% | 51.79% | **51.95%** | 0.25057 |
| | Raw Black 76 | 307 / 685 | 44.82% | 0.00% | 100.00% | 50.00% | 0.25028 |
| | Calibrated Black 76 | 358 / 685 | 52.26% | 50.26% | 54.72% | 52.49% | 0.24755 |
| | Always up | 378 / 685 | 55.18% | 100.00% | 0.00% | 50.00% | — |
| | Raw V3 pricing probability | 384 / 685 | 56.06% | 98.94% | 3.26% | 51.10% | 0.24605 |
| | Prior session's same-contract direction | 359 / 685 | 52.41% | 57.14% | 46.58% | 51.86% | — |
| Nov 2024–Nov 2026 | **V3 equal-class forecast** | **262 / 504** | **51.98%** | 51.45% | 52.63% | **52.04%** | 0.25385 |
| | Raw Black 76 | 228 / 504 | 45.24% | 0.00% | 100.00% | 50.00% | 0.25033 |
| | Calibrated Black 76 | 255 / 504 | 50.60% | 52.90% | 47.81% | 50.35% | 0.24830 |
| | Always up | 276 / 504 | 54.76% | 100.00% | 0.00% | 50.00% | — |
| | Raw V3 pricing probability | 273 / 504 | 54.17% | 92.75% | 7.46% | 50.10% | 0.25275 |
| | Prior session's same-contract direction | 251 / 504 | 49.80% | 53.99% | 44.74% | 49.36% | — |

In the separate 2020–2022 test, V3 called 345 rises and 340 declines. It identified **197 of 378 rises and 159 of 307 declines**. Five unchanged closes were excluded from the binary target. In the recent reanalysis, V3 called 250 rises and 254 declines and identified **142 of 276 rises and 120 of 228 declines**. All 504 scored moves were nonflat. The final origin of each sample had no next close inside that sample.

| V3 minus comparator, percentage points | Jan 2020–Oct 2022 | Nov 2024–Nov 2026 |
|---|---:|---:|
| Ordinary accuracy vs raw Black 76 | +7.15 [ +2.19, +11.82 ] | +6.75 [ +1.19, +12.50 ] |
| Balanced accuracy vs raw Black 76 | +1.95 [ −1.41, +5.40 ] | +2.04 [ −1.58, +5.81 ] |
| Ordinary accuracy vs calibrated Black 76 | −0.29 [ −5.55, +4.67 ] | +1.39 [ −3.97, +6.75 ] |
| Balanced accuracy vs calibrated Black 76 | −0.54 [ −5.68, +4.62 ] | +1.69 [ −3.65, +7.01 ] |

Brackets give paired 95% block-bootstrap intervals. The raw pricing rule calls a decline at every origin. V3 improved ordinary accuracy relative to that rule in both samples. The intervals for balanced accuracy span zero in both. The calibrated Black control led by two correct calls in the earlier test, and V3 led by seven in the recent reanalysis. Always up earned higher ordinary accuracy in both periods. On the Brier score, which measures probability error and rewards lower values, both Black comparators scored better than the equal-class V3 model in both periods.

The daily forecasts include each contract, both closing trades and every rule's prediction. The full results include training-frequency controls, log loss and monthly breakdowns. [Earlier daily forecasts](reference/tx_direction_balanced_early_forecasts.csv) · [Earlier full results](reference/tx_direction_balanced_early_results.json) · [Recent daily forecasts](reference/tx_direction_balanced_recent_forecasts.csv) · [Recent full results](reference/tx_direction_balanced_recent_results.json)

## Historical replication and recent reanalysis

| Analysis | Development | Test | Role |
|---|---|---|---|
| Earlier historical replication | July 2017 through December 2019 | January 2020 through October 2022 | Separate test era ending before the first directional study’s development period |
| Recent reanalysis | November 2022 through October 2024 | November 2024 through November 2026 | The 504-session test had already been scored for the first rule |

The earlier model was fitted on 615 nonflat moves whose outcomes were available by December 2019. Validation selected the three smile inputs and three daily-bar inputs. The recent model was refitted independently on 479 nonflat moves and selected all 14 inputs. Both fits selected 90% covariance shrinkage toward the diagonal. The first study's inability to detect declines motivated this follow-up, making the 504-session reanalysis exploratory. The earlier period was reserved as a separate directional test. Both analyses are retrospective, and some market windows had also been used for separate option studies. [Protocol before the separate test](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/cc5022c11283897cee0dc5cbd37534dbeca77572) · [Both fitted models before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/5ef0fca96fb2f326ac7143f496b20650f170973b)

## Decision rule

The contract, last-trade target, daily TXO calibration, fallback volatility and market cut remain as defined in the original directional protocol. Each continuous input is mapped into the interval from −1 to +1 by comparing its current value with the preceding 20 issued observations. Ties receive half weight. With fewer than ten past observations the rank feature is set to zero. Only origin features enter these histories.

The candidate input sets use the three smile variables, the smile variables plus the three daily-bar variables, or all nine original variables plus five additional terms. The additional terms are sine and cosine of the origin weekday over a five-day cycle, a calendar-month edge indicator (days 1–3 or 27 onward), and two interactions between the flat-volatility rank and the ranks for close location and the overnight gap.

A linear discriminant assigns equal prior weight to up and down moves. Estimate each class mean and average the two within-class covariance matrices with equal class weight. Shrink this matrix toward its diagonal at strengths 0.1, 0.5 or 0.9 and add a diagonal floor of 0.0001. Writing the two means as $\mu_U,\mu_D$ and this covariance as $S$, the decision score is

$$
\ell(x) = [x-(\mu_U+\mu_D)/2]^\top S^{-1}(\mu_U-\mu_D).
$$

A nonnegative score calls a rise. The estimated probability under the empirical training prior $\pi$ is the logistic transform of $\ell+\log(\pi/(1-\pi))$. Thus the equal-class decision threshold on this empirical probability is $\pi$. Brier score and log loss use the empirical-prior probability.

Early model selection uses six expanding validation quarters from July 2018 through December 2019. The recent fit uses the four original validation quarters. A training label must be realized strictly before its validation quarter. Among candidates with both pooled validation recalls at least 35%, select the highest balanced accuracy, then the lowest log loss and stronger shrinkage. If none clears the recall floor, select the highest minimum recall first. The calibrated Black control applies the identical procedure to the trailing rank of the Black 76 probability. Other controls include raw Black 76, raw V3, the training frequency, always up and persistence.

The uncertainty estimates pair all forecasts by date. Both ordinary and balanced accuracy differences use the prespecified ten-session circular block bootstrap, 5,000 replicates and seed 7603. The separate test era and the recent reanalysis retain their own scores.

## Reproduction

Use Python 3.12 and NumPy 2.3.5. From the repository root, install the dependency and run the unit tests. The default replay recomputes both samples' metrics and uncertainty intervals from the published daily forecasts. It also refits the recent model from the bundled observations and checks each forecast.

```bash
python3 -m pip install numpy==2.3.5
python3 -m unittest tests.test_tx_direction_balanced
python3 -m tests.replay_tx_direction_balanced
```

To rebuild the earlier replication from the official reports and the native pricing engine, run the following from the repository root. Preparing the test data from September 2019 supplies warm-up observations for the January 2020 forecasts. The score covers 2020–2022 only.

```bash
python3 -m scripts.tx_direction prepare --start 2017-07-01 --end 2019-12-31 --backend cpu --cache cache/tx-direction --out runs/tx_early_train
python3 -m scripts.tx_direction_balanced fit --era early --data runs/tx_early_train --out runs/tx_early_fit
python3 -m scripts.tx_direction prepare --start 2019-09-01 --end 2022-10-31 --backend cpu --cache cache/tx-direction --out runs/tx_early_test
python3 -m scripts.tx_direction_balanced evaluate --data runs/tx_early_test --profile runs/tx_early_fit/profile.json --out runs/tx_early_score
python3 -m tests.replay_tx_direction_balanced --early-train runs/tx_early_train --early-test runs/tx_early_test
```

For the recent reanalysis, use the training and test inputs produced by the [original directional reproduction](DIRECTION.md#reproduction). The evaluator selects its dates from the era recorded in the fitted profile.

```bash
python3 -m scripts.tx_direction_balanced fit --era recent --data runs/tx_dir_train --out runs/tx_recent_balanced_fit
python3 -m scripts.tx_direction_balanced evaluate --data runs/tx_dir_test --profile runs/tx_recent_balanced_fit/profile.json --out runs/tx_recent_balanced_score
python3 -m tests.replay_tx_direction_balanced --early-train runs/tx_early_train --early-test runs/tx_early_test --raw-cache cache/tx-direction
```

The full replay checks the six reconstructed 2017–2022 input files against their SHA-256 digests, refits both profiles, and compares every daily probability and call. The optional raw audit checks both closing trades and the label against official TX exports for the same delivery month. Use the CPU backend to reproduce the archived feature digests. [Earlier input checksums](data/tx_direction/early_snapshot.json) · [Official download sources](reference/tx_direction_sources.json)

To issue a forecast at a single close, use a prepared feature file that begins at least 40 regular sessions before the requested origin. The forecast uses the preceding 20 observations to rank its inputs, some of which also require 20 sessions of price history.

```bash
python3 -m scripts.tx_direction_balanced predict --as-of 2026-11-30 --data runs/tx_dir_test --profile reference/tx_direction_balanced_recent_profile.json
```
