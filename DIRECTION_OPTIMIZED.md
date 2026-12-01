# Predicting the next TX futures close against accuracy-tuned Black 76

**The optimized V3 system made more correct next-session TX forecasts than accuracy-tuned Black 76 in each of four historical periods.** It also led the Black 76 system offered the same additional cash and options indicators in each period. Across 2,535 moves, V3 scored 1,401 correct, the published accuracy-tuned Black control scored 1,344 and the control with the same market inputs scored 1,377.

| Test origins and outcomes | Moves | Optimized V3 | Accuracy-tuned Black 76 | Black 76 with the same market inputs | Always up |
|---|---:|---:|---:|---:|---:|
| Jan 2009–Dec 2011, reserved historical test | 745 | **401 (53.83%)** | 387 (51.95%) | 393 (52.75%) | 417 (55.97%) |
| Jan 2015–Jun 2017, reanalysis | 601 | **342 (56.91%)** | 323 (53.74%) | 333 (55.41%) | 318 (52.91%) |
| Jan 2020–Oct 2022, reanalysis | 685 | **375 (54.74%)** | 364 (53.14%) | 373 (54.45%) | 378 (55.18%) |
| Nov 2024–Nov 2026, reanalysis | 504 | **283 (56.15%)** | 270 (53.57%) | 278 (55.16%) | 276 (54.76%) |
| **Total** | **2,535** | **1,401 (55.27%)** | **1,344 (53.02%)** | **1,377 (54.32%)** | **1,389 (54.79%)** |

The registered 2009–2011 test used 738 nonflat development outcomes ending on 31 December 2008. Its fitted V3 rule used the option smile signal, the cash-futures basis and the imbalance between TXO call and put volume. V3 called 266 of 417 rises and 135 of 328 declines correctly. Accuracy-tuned Black detected 108 declines, and the Black rule with the additional inputs detected 67. Always predicting a rise gave 16 more correct calls than V3 in this test. [Test protocol fixed before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/4fd996e5d1c890f66854d2eaf81bfec24931f650) · [Frozen implementation and fitted profiles](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/f9951cf938e3e3567901d9330210091c4bac78a5)

| Period | V3 alone correct / accuracy-tuned Black alone correct | V3 gain in accuracy, percentage points (paired 95% interval) | V3 alone correct / Black with the same inputs alone correct | V3 gain in accuracy, percentage points (paired 95% interval) |
|---|---:|---:|---:|---:|
| 2009–2011 | 209 / 195 | +1.88 (−3.76 to +7.38) | 68 / 60 | +1.07 (−1.61 to +3.76) |
| 2015–2017 | 71 / 52 | +3.16 (−0.33 to +6.82) | 45 / 36 | +1.50 (−1.50 to +4.33) |
| 2020–2022 | 64 / 53 | +1.61 (−1.31 to +4.38) | 52 / 50 | +0.29 (−2.63 to +3.21) |
| 2024–2026 | 36 / 23 | +2.58 (0.00 to +5.36) | 31 / 26 | +0.99 (−1.98 to +4.17) |

Every interval for the gain over a Black control includes zero. Three periods contributed to the method's development, so the four-period totals are descriptive. The prior V3 specification had 317, 378 and 275 correct calls on those three periods. The update gained 25 on the first, lost three on the second and gained eight on the third. The raw audit matched all 2,535 signed moves to official regular-session last trades on the origin delivery month. Twelve flat moves and one final origin per period were excluded. [Prior V3 results](DIRECTION_ACCURACY.md)

| Period | Selected V3 inputs | V3 correct rises / declines | Selected inputs of the Black system with the same choices | Evidence |
|---|---|---:|---|---|
| 2009–2011 | V3 signal, cash basis and option volume | 266 / 135 | Black signal, cash basis and wing premiums | [Profile](reference/tx_direction_optimized/independent_profile.json) · [Daily calls](reference/tx_direction_optimized/independent_forecasts.csv) · [Results](reference/tx_direction_optimized/independent_summary.json) |
| 2015–2017 | V3 signal, cash basis and wing premiums | 299 / 43 | Black signal, cash basis and wing premiums | [Profile](reference/tx_direction_optimized/confirmation_profile.json) · [Daily calls](reference/tx_direction_optimized/confirmation_forecasts.csv) · [Results](reference/tx_direction_optimized/confirmation_summary.json) |
| 2020–2022 | V3 signal and cash basis | 352 / 23 | Wing premiums alone | [Profile](reference/tx_direction_optimized/early_profile.json) · [Daily calls](reference/tx_direction_optimized/early_forecasts.csv) · [Results](reference/tx_direction_optimized/early_summary.json) |
| 2024–2026 | Option volume alone | 267 / 16 | Black signal, cash basis and wing premiums | [Profile](reference/tx_direction_optimized/recent_profile.json) · [Daily calls](reference/tx_direction_optimized/recent_forecasts.csv) · [Results](reference/tx_direction_optimized/recent_summary.json) |

In 2024–2026 the V3 system chose the market-wide call/put volume signal alone. The Black 76 system could choose the same rule. Its validation favored its own probability together with the basis and wing premiums.

## Always up against the two Black 76 controls

Always up correctly called all 1,389 rises in the 2,535 scored moves. It finished **45 correct calls ahead of accuracy-tuned Black 76** and **12 ahead of Black 76 with the same market inputs as V3**. On days when a Black control predicted a decline, a realized rise added one to the always-up lead and a realized decline subtracted one. All other calls contributed zero to the difference.

| Period | Always up alone correct / accuracy-tuned Black alone correct | Always-up lead | Always up alone correct / Black with additional inputs alone correct | Always-up lead |
|---|---:|---:|---:|---:|
| Jan 2009–Dec 2011, reserved | 138 / 108 | +30 | 91 / 67 | +24 |
| Jan 2015–Jun 2017 | 30 / 35 | −5 | 45 / 60 | −15 |
| Jan 2020–Oct 2022 | 45 / 31 | +14 | 32 / 27 | +5 |
| Nov 2024–Nov 2026 | 29 / 23 | +6 | 17 / 19 | −2 |
| **Total** | **242 / 197** | **+45** | **185 / 173** | **+12** |

The same-day comparison gives the constant rule exactly one correct call per realized rise. For each period, the [offline replay](#reproduce-the-study) reports both signed differences under `always_up_net_correct`.

The follow-up study tracks each of the 151 rises missed by the original V3 in 2009–2011. It compares cutoffs fitted through 2008 with cutoffs recalibrated on those dates, then tests the latter on 2012–2014. [Missed rises, later forecasts and matched Black controls](DIRECTION_RISE_RECALL.md)

## Historical test protocol

The primary comparison counts correct up or down forecasts for the next regular close of the same monthly TX future. The challenger and Black 76 use the same eligible origins, training dates, chronological validation quarters, accuracy objective, four candidate minority fractions (10%, 20%, 35% and 50%), threshold estimator and tie-breaks. Both issue a direction at every eligible origin. The comparator uses the published Black 76 probability and calibration procedure. On the three previously scored periods its calls must reproduce the published accuracy-tuned calls date by date.

January 2009 through December 2011 was reserved for a separate historical test. Its fitting data cover January 2006 through December 2008. The six validation quarters start in July 2007. Only outcomes strictly earlier than each validation quarter may enter its fit. The test inputs start in October 2008 to warm up causal features. The model specification and fitted profiles were fixed before scoring the reserved period. The previously published 2015–2017, 2020–2022 and 2024–2026 periods are retrospective comparisons for this optimization.

The target uses the origin contract's regular-session last trades. The tables display the counts of up and down moves called correctly, always-up results, and wins and losses on dates when the two rules disagree. The study estimates a paired 95% circular block-bootstrap interval for the accuracy difference using ten-session blocks, 5,000 resamples and seed 7603. All eligible origins entered the evaluation.

## Fitting the two directional systems

The registered comparator is the published accuracy-tuned Black 76 rule. A second Black 76 system receives exactly the same additional market inputs, feature menu and threshold search as V3. V3 starts from the ranked one-session up probability of the fitted V3 smile. Black starts from the ranked up probability of its flat-volatility fit. An expanding sequence of earlier validation quarters selects among seven input sets for each system. Five include the model-specific signal, used alone or with the cash basis, the basis and wing premiums, the basis and option volume, or all three market indicators. The remaining two use wing premiums alone or option volume alone. These last two specifications are identical for both systems. Both use the published covariance shrinkage of 0.9.

The cash basis is `log(TAIEX cash close / selected TX last trade) / one-session volatility`. The volatility comes from the original pipeline's flat TXO fit or its documented trailing-volatility fallback. The wing indicator compares the closing midpoint of a call 2.5% above the future with the midpoint of a put 2.5% below it, using the origin contract's delivery month. Each midpoint is linearly interpolated between quoted strikes within 10% log-moneyness. The bid must be positive, and the spread must be at most 40% of the midpoint. An unbracketed strike gives a missing reading. The volume indicator compares call volume with put volume across all outright TXO series in the regular session. Both comparisons use the difference divided by the sum. Each market indicator is ranked against up to 20 preceding sessions, with a neutral score when it is missing or fewer than ten past readings are available.

The earlier backtests were examined during method development. Candidate signals included futures bars, alternative option wings, put/call activity and cash-futures spreads. Only the 2009–2011 period was reserved throughout this optimization. All eligible dates in that period are scored once with the selected coefficients and fixed training cutoffs.

## Reproduce the study

Python 3.12 and NumPy 2.3.5 reproduce the daily calls and the paired intervals. The bundled observations include the training and test inputs for all four periods. The replay checks each input digest, refits the three forecast rules, compares the daily calls and recomputes the summary. On Windows use `py -3.12` in place of `python3`.

```bash
python3 -m pip install numpy==2.3.5
python3 -m unittest tests.test_tx_direction tests.test_tx_direction_balanced tests.test_tx_direction_accuracy tests.test_tx_direction_optimized
python3 -m tests.replay_tx_direction_optimized
```

To download the underlying market reports and reconstruct the inputs, run the following from the repository root with the C++17 CPU build tools installed. The first command downloads raw dated TAIFEX futures, option and settlement-calendar files, plus the corresponding TAIEX cash-index observations from FinMind. It then recalculates the original option fits, constructs the market indicators, verifies the frozen fits and checks the last trades of the origin contract independently. Use `--era independent` for only the 2009–2011 test. Omit `--era` to rebuild all four periods. The second command repeats the reconstruction offline after the cache is populated.

```bash
python3 -m tests.replay_tx_direction_optimized --from-exchange --cache cache/tx-direction
python3 -m tests.replay_tx_direction_optimized --from-exchange --cache cache/tx-direction --offline
```

To issue a single forecast using the frozen recent profile, extract the prepared daily inputs into a new directory. Prediction reads the dated features and market indicators through the requested close. This command works with the outcome file removed.

```bash
python3 -m zipfile -e data/tx_direction/optimized_recent.zip runs/tx_optimized_inputs
python3 -m scripts.tx_direction_optimized predict --data runs/tx_optimized_inputs/test --as-of 2026-11-30 --profile reference/tx_direction_optimized/recent_profile.json
```

For new inputs, run `python3 -m scripts.tx_direction prepare` on a range that starts on the first day of a month and provides at least 40 earlier regular sessions of warm-up. Then use `python3 -m scripts.tx_direction_optimized signals --data DATA --cache CACHE --out SIGNALS`. Pass both `--data DATA` and `--signals SIGNALS` to `fit`, `evaluate` or `predict`. Each output command requires a fresh output directory. [Original data preparation](DIRECTION.md#reproduction) · [Bundled input checksums](data/tx_direction/optimized_snapshot.json)

The cash input uses each session's TAIEX closing index. The TWSE regular equity session ordinarily closes at 13:30 Taiwan time and the regular TX contract at 13:45. The monthly TX selection rolls after the tenth. Daily reports identify the dates of the observations. They do not record the historical time at which a download became available or establish execution prices for a strategy. The study uses only the dated cash close from the FinMind TAIEX series. [TWSE trading hours](https://www.twse.com.tw/en/products/system/trading.html) · [TAIFEX TX specifications](https://www.taifex.com.tw/enl/eng2/tX) · [Official cash-index dataset](https://data.gov.tw/en/datasets/11755) · [FinMind data documentation](https://finmind.github.io/tutor/TaiwanMarket/Technical/)

Each of the eight cash queries is pinned by the SHA-256 digest of the sorted ISO date and two-decimal close. Raw quote downloads are pinned by their original bytes. Calendar hashes cover the sorted expiry mapping. [Cash queries and digests](reference/tx_direction_cash_sources.json) · [494 TAIFEX files for the new period](reference/tx_direction_optimized_sources.json) · [2012–2017 TAIFEX files](reference/tx_direction_accuracy_sources.json) · [2017–2026 TAIFEX files](reference/tx_direction_sources.json)
