# Forecasting both rises and declines of the TX future

A forecast at the regular close follows the same TX delivery month to its next regular close. This study selects V3 for its ability to call moves in both directions. The earlier rule recovered 151 historical rises after fitting on those same dates and retained four correct declines. On the following three years it recognized two declines in 330. [Earlier rise-recovery study](DIRECTION_RISE_RECALL.md)

## Historical results

On the 2009–2011 test, the two-sided V3 caught 132 of 328 declines and 245 of 417 rises. The earlier rise-focused V3 with only pre-2009 data caught six declines and 412 rises. On 2012–2014 the two-sided model caught 153 of 330 declines and 229 of 410 rises. The earlier rise-focused V3 fitted through 2011 caught two declines and 406 rises. Each count uses the next regular close of the delivery selected at the forecast origin.

| Scored period | V3 correct rises | V3 correct declines | V3 total correct | Matched Black, single signal | Matched Black, same market inputs | Always up |
|---|---:|---:|---:|---:|---:|---:|
| Jan 2009–Dec 2011 | 245 / 417 | 132 / 328 | 377 / 745 | 376 | 380 | 417 |
| Jan 2012–Dec 2014 | 229 / 410 | 153 / 330 | 382 / 740 | 353 | 378 | 410 |
| Jan 2015–Jun 2017 | 196 / 318 | 129 / 283 | 325 / 601 | 296 | 304 | 318 |
| Jan 2020–Oct 2022 | 203 / 378 | 140 / 307 | 343 / 685 | 343 | 346 | 378 |
| Nov 2024–Nov 2026 | 163 / 276 | 91 / 228 | 254 / 504 | 251 | 257 | 276 |
| **Pooled** | **1,036 / 1,799** | **645 / 1,476** | **1,681 / 3,275** | **1,619** | **1,665** | **1,799** |

V3 identified 43.70% of actual declines and 57.59% of actual rises. Of its 1,408 down forecasts, 645 were correct (45.81%). Pooled balanced accuracy was 50.64% for V3, 49.35% for single-signal Black and 50.56% for Black with the same market inputs. Both Black controls caught more actual declines in total (716 and 705). V3's pooled harmonic mean of the two recalls was 49.69%, compared with 49.34% and 50.41% for Black. The matched Black model led on that specific measure. The period-level paired intervals are reproduced alongside the counts. [Aggregate results and forecast digests](reference/tx_direction_two_sided/results.json) · [Method and profiles fixed before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/1853ddbf39c0d3b75580476ff39455de79751341)

Among the 151 rises the original accuracy-tuned V3 missed in 2009–2011, the two-sided model recovered 60. It also missed 81 rises the original V3 called correctly. Its 132 correctly forecast declines comprised 66 already caught and 66 newly caught. The original accuracy-tuned V3 scored 401 on this period, compared with 377 for this two-sided fit.

## Fit and evaluation protocol

For each candidate, pool predictions from the chronological validation folds and count the fraction of rises caught, U, and the fraction of declines caught, D. Maximize their harmonic mean, 2UD/(U+D), with a score of zero when either class is entirely missed. Exact ties favor the higher smaller recall, more correct forecasts, fewer features, higher covariance shrinkage and a score quantile closer to the median, in that order. The remaining ties follow the published search order.

At every fold, fit a shrinkage linear discriminant on observations whose next close was already known before validation began. Both classes receive equal weight when estimating the score. Test score cutoffs from the 30th to the 60th training percentile in increments of five percentile points. Shrinkage is 0.5 or 0.9. Scores and cutoffs are rounded to 12 decimals and a tie gives an up forecast. Refit the selected specification once on its full development window. All three models use the identical validation calendar, objective, shrinkage options and percentile grid.

V3 and the matched Black control have the same twelve market feature groups, including a group using only the model's own option score. V3 supplies the rank of its smile-implied up signal, and Black supplies the rank of its own up probability. The single-signal Black control receives its own score alone. Available market inputs include the cash–futures basis, put/call wing premiums and trading volumes, intraday and overnight movements, momentum and the futures curve. Two additional inputs measure the cash index return and its difference from the same-contract TX return over the preceding session, each divided by current daily volatility. A delivery roll suppresses this second reading, and missing cash resets the consecutive-session calculation. Each underlying series is ranked against up to 20 preceding sessions. The two volatility interactions multiply the corresponding ranks. [Feature groups and selection code](scripts/tx_direction_two_sided.py)

| Fitting window | Later scoring window | Validation folds |
|---|---|---:|
| Jan 2006–Dec 2008 | Jan 2009–Dec 2011 | 6 |
| Jan 2009–Dec 2011 | Jan 2012–Dec 2014 | 6 |
| Jan 2012–Dec 2014 | Jan 2015–Jun 2017 | 6 |
| Jul 2017–Dec 2019 | Jan 2020–Oct 2022 | 6 |
| Nov 2022–Oct 2024 | Nov 2024–Nov 2026 | 4 |

The first two scoring windows address the earlier rise-recovery study directly. The additional three windows measure performance across the other historical periods in the repository. Each fit uses strictly earlier data. Results from other models on these periods were already known when designing this study. Report all five windows, outcomes in each direction, total hits, both equally optimized Black controls and always up. For 2009–2011, also recount individually the 151 rises missed by the original V3 and the original 135 correct declines. Use regular-session reports and the existing verified inputs. For 2012–2014, prepend October–December 2011 to the existing 2012–2014 input series for rank warm-up. Price changes used for scoring are confined to their scoring window.

## A second signal for the original down calls

The two-sided model lost some rises that the original accuracy model had already identified in 2009–2011. This follow-up keeps every original up call. For an original down call, switch to up only when the separately fitted two-sided score exceeds a calibration threshold. Set that threshold to the lowest value that retains at least two thirds of the original correct declines in the calibration period. For n such declines this is the ordered score at rank ceil(2n/3), counting from one. Ties keep the original down call. With zero correct declines to calibrate, keep the original decisions. The fraction was a design choice and is fixed for all three models and all periods.

Keep the original V3 and the two original Black scores fitted through 2008 throughout this check. On 2009–2011, use the second scores and thresholds fitted through 2008. On 2012–2014, use the second scores and thresholds fitted through 2011. Since earlier comparisons on both windows motivated this second rule, also score the identical through-2011 profiles on July 2017–December 2019. This additional window did not enter either through-2011 fit or the choice of the two-thirds threshold. Those market data were used to train a different model for 2020. Use April–June 2017 for rank warm-up and report the additional window regardless of performance. Both Black controls receive the same confirmation and protection rule.

### Results when a second signal confirms bearish calls

| Scored period | Correct rises | Correct declines | Total correct | Matched Black, single signal | Matched Black, same market inputs | Always up |
|---|---:|---:|---:|---:|---:|---:|
| Jan 2009–Dec 2011, fitted through 2008 | 325 / 417 | 69 / 328 | 394 / 745 | 387 | 393 | 417 |
| Jan 2012–Dec 2014, fitted through 2011 | 323 / 410 | 82 / 330 | 405 / 740 | 354 | 396 | 410 |
| Jul 2017–Dec 2019, same through-2011 profile | 252 / 352 | 84 / 263 | 336 / 615 | 325 | 337 | 352 |

On 2009–2011 the rule preserved all 266 original correct up calls, recovered 59 of the original 151 missed rises and kept 69 of the 135 original correct down calls. The 59 gains and 66 losses put it seven behind the original V3 in total correct calls. On 2012–2014 it recovered 71 rises and kept 82 of the 130 originally correct down calls, adding 23 correct forecasts to the original 382. On the additional period it recovered 51 rises and kept 84 of 128 original correct declines, adding seven correct forecasts. The two-thirds protection applies during calibration. The observed retention fractions on the three later windows were 51.1%, 63.1% and 65.6%.

On 2012–2014 this variant gained 51 correct calls over matched single-signal Black and nine over matched Black with the same market inputs. The 95% paired block-bootstrap intervals for the accuracy differences were +2.57 to +11.22 percentage points and −2.30 to +4.86 points, respectively. On July 2017–December 2019, matched Black with the same market inputs led V3 by one correct call. The constant up rule scored higher in total correct calls on each of these three periods. [Confirmation results and forecast digests](reference/tx_direction_two_sided/confirmation_results.json) · [Confirmation rule and profiles fixed before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/85b46c3e2a10a8d88aca513129ff59f3946a6ac8)

## Reproduce the study

From the repository root, refit all five two-sided profiles and both confirmation thresholds, reproduce every forecast and check the SHA-256 of each local ledger. The default replay uses the existing bundled inputs. The full source replay downloads the dated TAIFEX futures and options files and TAIEX cash closes, rebuilds the inputs, and independently checks the signed TX moves from the futures reports. Add `--offline` after populating the raw cache. [Bundled input hashes](data/tx_direction/optimized_snapshot.json) · [TAIFEX files for 2006–2011](reference/tx_direction_optimized_sources.json) · [TAIFEX files for 2012–2017](reference/tx_direction_accuracy_sources.json) · [TAIFEX files for 2017–2026](reference/tx_direction_sources.json) · [Cash input hashes](reference/tx_direction_cash_sources.json)

```bash
python3 -m pip install numpy==2.3.5
python3 -m tests.replay_tx_direction_two_sided --out runs/two_sided_audit
python3 -m tests.replay_tx_direction_two_sided --from-exchange --cache cache/tx-direction
```

The two 151-row audits in the output directory are `original_151_rises.csv` and `confirmed_original_151_rises.csv`. The latter shows where the confirmation rule retained a down call or recovered a rise on each of those dates.

To fit and evaluate the models for 2009–2011 directly, use fresh output directories. Inference needs the feature and market-signal files through the chosen origin. The single-origin prediction works with the outcome file removed. The recent profile and the recent input bundle can be used in the same way.

```bash
python3 -m zipfile -e data/tx_direction/optimized_independent.zip runs/two_sided_inputs_example
python3 -m scripts.tx_direction_optimized fit-both --era independent --data runs/two_sided_inputs_example/train --out runs/two_sided_fit
python3 -m scripts.tx_direction_optimized evaluate --profile runs/two_sided_fit/profile.json --data runs/two_sided_inputs_example/test --out runs/two_sided_test
python3 -m scripts.tx_direction_optimized fit-confirm --base-profile reference/tx_direction_optimized/independent_profile.json --direction-profile runs/two_sided_fit/profile.json --data runs/two_sided_inputs_example/train --out runs/confirm_fit
python3 -m scripts.tx_direction_optimized evaluate --profile runs/confirm_fit/profile.json --data runs/two_sided_inputs_example/test --out runs/confirm_test
python3 -m scripts.tx_direction_optimized predict --profile runs/confirm_fit/profile.json --data runs/two_sided_inputs_example/test --as-of 2009-02-06
```

For the most recent two-sided specification, issue a single forecast directly from the fitted profile.

```bash
python3 -m zipfile -e data/tx_direction/optimized_recent.zip runs/two_sided_recent_inputs
python3 -m scripts.tx_direction_optimized predict --data runs/two_sided_recent_inputs/test --as-of 2026-11-30 --profile reference/tx_direction_two_sided/recent_profile.json
```
