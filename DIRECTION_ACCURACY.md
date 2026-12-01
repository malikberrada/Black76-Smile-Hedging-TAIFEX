# V3 optimization for correct TX futures directions

**V3 made more correct calls than the previously specified calibrated Black 76 rule in all three historical samples.** It gained 22 correct calls in the separate historical test and 20 in each reanalysis. Giving Black 76 the same accuracy-based threshold search changed the historical confirmation result.

## Results

| Test period | Scored moves | V3 correct | Published calibrated Black 76 | Gain in correct calls | Accuracy-tuned Black 76 | Always up |
|---|---:|---:|---:|---:|---:|---:|
| Jan 2015–Jun 2017, separate historical test | 601 | **317 (52.75%)** | 295 (49.08%) | **+22** | 323 (53.74%) | 318 (52.91%) |
| Jan 2020–Oct 2022, reanalysis | 685 | **378 (55.18%)** | 358 (52.26%) | **+20** | 364 (53.14%) | 378 (55.18%) |
| Nov 2024–Nov 2026, reanalysis | 504 | **275 (54.56%)** | 255 (50.60%) | **+20** | 270 (53.57%) | 276 (54.76%) |

The historical confirmation used a profile fitted to 740 nonflat moves whose outcomes were known by December 2014. Compared with the published Black rule fitted to those same dates, V3 was uniquely correct on 144 moves and Black uniquely correct on 122. The accuracy-tuned Black control beat V3 by six correct calls on that separate test. V3 led that control by 14 and five calls on the two reanalyses. [Protocol before evaluation](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/79b7fb4b7512727c40815db134ad364106df952d) · [All three profiles fixed before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/4c0ad2c9e9e4b5fa9d9d13f89664107542b288ad)

| Test period | V3 rises detected | V3 declines detected | V3 balanced accuracy | Accuracy gain vs published calibrated Black 76, percentage points (paired 95% interval) |
|---|---:|---:|---:|---:|
| Jan 2015–Jun 2017 | 286 / 318 | 31 / 283 | 50.45% | +3.66 (−2.00 to +9.32) |
| Jan 2020–Oct 2022 | 312 / 378 | 66 / 307 | 52.02% | +2.92 (−1.61 to +7.30) |
| Nov 2024–Nov 2026 | 252 / 276 | 23 / 228 | 50.70% | +3.97 (−0.79 to +8.93) |

Across the three nonoverlapping periods, V3 made 970 correct calls on 1,790 moves, compared with 908 for the published calibrated Black rule, 957 for accuracy-tuned Black and 972 for always up. These totals are descriptive. Each interval for the improvement over the published Black rule contains zero. V3 called a rise on 1,548 occasions and identified 120 of the 818 realized declines. Its probabilities had slightly higher Brier error than calibrated Black in all three samples. In the two reanalyses, the previous equal-class V3 model detected 159 and 120 declines, respectively. [Equal-class model results](DIRECTION_BALANCED.md#test-results)

The raw-data audit matched all 1,790 movements to the regular-session last trades for the origin contract. It found nine unchanged closes across the three samples, which the binary target excludes. The final session in each period had no next close inside that period.

| Period | Fitted parameters | Daily forecasts | Full results and monthly counts |
|---|---|---|---|
| 2015–2017 | [2012–2014 fit](reference/tx_direction_accuracy_confirmation_profile.json) | [601 forecasts](reference/tx_direction_accuracy_confirmation_forecasts.csv) | [Results](reference/tx_direction_accuracy_confirmation_results.json) |
| 2020–2022 | [2017–2019 fit](reference/tx_direction_accuracy_early_profile.json) | [685 forecasts](reference/tx_direction_accuracy_early_forecasts.csv) | [Results](reference/tx_direction_accuracy_early_results.json) |
| 2024–2026 | [2022–2024 fit](reference/tx_direction_accuracy_recent_profile.json) | [504 forecasts](reference/tx_direction_accuracy_recent_forecasts.csv) | [Results](reference/tx_direction_accuracy_recent_results.json) |

## Evaluation protocol

The primary outcome is the number of correctly predicted next-session moves of the same monthly TX future. V3 and each comparator issue one call on every eligible regular-session origin. The prior equal-class study recorded 358 correct calls for calibrated Black 76 in January 2020–October 2022 and 255 in November 2024–November 2026. Those two periods are reanalyses here. A separate historical test uses January 2015 through June 2017, before the other directional studies. Its training period is January 2012 through December 2014. Its date range is fixed before scoring. The training and test boundaries for the two reanalyses follow the published study. Each fit uses only its own era's training outcomes. [Previous experiment](DIRECTION_BALANCED.md)

The target compares the two regular-session last trades of the contract selected at the forecast origin. Ties, missing next-session closing trades for the selected contract and origins whose outcome would be outside the study window are counted separately and excluded from binary scoring. The contract rule and daily option and futures features are shared with the earlier directional models. [Target and feature construction](DIRECTION.md)

## Optimizing ordinary accuracy

The V3 score uses the same ranked features as the equal-class model, with covariance shrinkage of 0.9. The candidate input sets contain the three option-smile inputs, those inputs plus the three futures daily-bar inputs, or all 14 published inputs. The decision threshold is fitted to the training score distribution. Four candidate operating points allocate 10%, 20%, 35% or 50% of training forecasts to the less frequent realized direction. An up call requires a score at or above the fitted threshold. Tied scores can change the realized fraction. The threshold is fixed before the test and never uses ranks computed from later test scores.

Each candidate is evaluated on chronologically later validation quarters. A training outcome must be observed strictly before its validation quarter. The historical confirmation uses the six quarters beginning in July 2013. The two reanalyses retain their original folds. Selection maximizes the total number correct across folds. Ties favor higher worst-quarter accuracy, fewer inputs and then the larger minority fraction. Refit the chosen model and threshold on the full development sample. The original empirical-prior probability is retained for probability scoring, independently of the decision threshold.

The primary comparator is the published calibrated Black 76 direction rule, reconstructed with its original equal-class decision threshold. For the two known periods it must reproduce the published calls date by date. A second Black 76 comparator gets the same accuracy-based operating-point search as V3, using only the ranked Black 76 up probability. Always up and the previous same-contract direction provide additional controls. We report correct counts, separate up and down recall, dates on which only one of the paired models was correct, and 95% paired circular block-bootstrap intervals with ten-session blocks, 5,000 resamples and seed 7603. The separate historical test is reported individually whether the result is favorable or unfavorable.

## Reproduction

Use Python 3.12, NumPy 2.3.5 and the repository's C++17 toolchain. The published CPU run used Linux. On Windows, use `py -3.12` in place of `python3`. The first replay recomputes the results from every published daily forecast. It also refits the recent model from its bundled observations. The commands below use unused output directories.

```bash
python3 -m pip install numpy==2.3.5
python3 -m unittest tests.test_tx_direction_accuracy
python3 -m tests.replay_tx_direction_accuracy
```

Rebuild the separate 2015–2017 confirmation from TAIFEX as follows. The evaluation input starts in October 2014 to warm up the ranked signals before January 2015. Each `prepare` command downloads the dated TX and TXO reports, checks the applicable hashes, then calibrates the option slices on the CPU. Append `--offline` when reusing a populated cache. [454 dated official sources and hashes](reference/tx_direction_accuracy_sources.json)

```bash
python3 -m scripts.tx_direction prepare --start 2012-01-01 --end 2014-12-31 --backend cpu --cache cache/tx-direction --out runs/accuracy_history_train
python3 -m scripts.tx_direction_accuracy fit --era confirmation --data runs/accuracy_history_train --out runs/accuracy_history_fit
python3 -m scripts.tx_direction prepare --start 2014-10-01 --end 2017-06-30 --backend cpu --cache cache/tx-direction --out runs/accuracy_history_test
python3 -m scripts.tx_direction_accuracy evaluate --data runs/accuracy_history_test --profile runs/accuracy_history_fit/profile.json --out runs/accuracy_history_score
python3 -m tests.replay_tx_direction_accuracy --era confirmation --train runs/accuracy_history_train --test runs/accuracy_history_test --raw-cache cache/tx-direction
```

For the 2020–2022 and 2024–2026 reanalyses, use the earlier and recent datasets prepared by the linked instructions. Each check compares the empirical Black control with the preceding publication, refits both sets of optimized parameters, reconstructs every call and validates the origin contract's signed change against official TX reports. [Earlier dataset](DIRECTION_BALANCED.md#reproduction) · [Recent dataset](DIRECTION.md#reproduction)

```bash
python3 -m tests.replay_tx_direction_accuracy --era early --train runs/tx_early_train --test runs/tx_early_test --raw-cache cache/tx-direction
python3 -m tests.replay_tx_direction_accuracy --era recent --train runs/tx_dir_train --test runs/tx_dir_test --raw-cache cache/tx-direction
```

To issue a single call using a published profile, prepare the data through the requested close with at least 40 prior regular sessions of warm-up. Prediction reads only the feature file through the chosen date.

```bash
python3 -m scripts.tx_direction_accuracy predict --as-of 2026-11-30 --data runs/tx_dir_test --profile reference/tx_direction_accuracy_recent_profile.json
```
