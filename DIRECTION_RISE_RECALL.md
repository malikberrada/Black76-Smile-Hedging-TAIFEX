# Recovering rises missed by the TX futures direction model

The published V3 accuracy profile trained through 2008 missed 151 of the 417 rises in 2009–2011. It called 266 rises and 135 declines correctly. This study gives priority to recognizing every calibration rise while keeping as many correct down calls as possible. Each forecast targets the next regular-session last trade of the same TX delivery month. [Original forecast ledger](reference/tx_direction_optimized/independent_forecasts.csv)

## Results

The target window had 417 rises and 328 declines. The earlier-only cutoffs recovered 146 of the 151 missed rises and changed 129 previously correct down calls to up, adding 17 correct answers overall. Fitting the same procedure on the target window itself recovered all 151 and changed 131 previously correct down calls to up. This produced 421 correct answers, 20 more than the original V3 and four more than always up. The through-2011 rule called up 741 times in 745 observations. [Generate the 151 dated calls](#reproduce-the-results)

| Scored period | V3 rule | Correct rises | Correct declines | Total correct | Original missed rises recovered |
|---|---|---:|---:|---:|---:|
| 2009–2011 | Original V3, trained through 2008 | 266 / 417 | 135 / 328 | 401 / 745 | 0 / 151 |
| 2009–2011 | Cutoffs fitted through 2008 | 412 / 417 | 6 / 328 | 418 / 745 | 146 / 151 |
| 2009–2011 | Cutoffs fitted on 2009–2011 itself | 417 / 417 | 4 / 328 | 421 / 745 | 151 / 151 |
| 2012–2014 | Original V3, trained through 2008 | 252 / 410 | 130 / 330 | 382 / 740 | 0 / 158 |
| 2012–2014 | Cutoffs frozen through 2011 | 406 / 410 | 2 / 330 | 408 / 740 | 154 / 158 |

The historical 151 misses motivated this study. The through-2008 fit used only outcomes available by 31 December 2008. The separate through-2011 fit uses the outcomes on those 151 dates for calibration. [Protocol and through-2008 profile before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/e3e5885ca40abbfafc8c429de38fcb46cfc63b03) · [Through-2011 profile before the later evaluation](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/bedd604c3ab961536b108ea91908b7732133d21d)

| Scored period and cutoff fit | V3 correct | Black 76 single-score model, same cutoff search | Black 76 with the same market inputs, same cutoff search | Always up |
|---|---:|---:|---:|---:|
| 2009–2011, fitted through 2008 | 418 | 417 | 417 | 417 |
| 2009–2011, fitted on the scored period | 421 | 417 | 421 | 417 |
| 2012–2014, fitted through 2011 | 408 | 410 | 413 | 410 |

After the through-2011 fit, six of the 740 later forecasts called down. Two of these calls caught actual declines and four missed rises. V3 finished two correct forecasts behind always up and five behind Black with the same market inputs. The 95% paired block-bootstrap interval for V3's difference versus always up was −0.95 to +0.41 percentage points. The single pooled V3 cutoff was also evaluated as specified. Fitted through 2008, it recovered 149 of 151 misses with one correct decline (416 total). Fitted through 2011, the pooled V3 cutoff called up on all 740 later moves (410 correct). [Verified forecast file hashes](reference/tx_direction_recall/replay_checksums.json) · [Scores for the original, selected and pooled rules](reference/tx_direction_recall/results.json)

## Calibration and chronological checks

Keep the three published accuracy scores and their original weights. A stricter bearish signal can change an original down call to up. Every original up call stays up. The inputs are the origin session's existing ranked indicators. The search evaluates zero, one or two splits drawn from four indicators in a fixed order, starting with flat volatility and followed by cash-futures basis, relative wing premiums and call/put volume imbalance. Each split is at rank zero. A nonnegative rank enters the upper group. This gives eleven candidates with up to four groups each.

For a single pooled cutoff, take the lowest model score observed on a calibration rise. Keep a down call only when the original model calls down and the score is strictly below the cutoff. Scores entering this threshold are rounded to twelve decimals and a tie gives an up call. Each candidate partition uses this same rule within each group with at least twenty calibration rises. Groups with fewer rises use the pooled cutoff. Select the candidate retaining the most actual declines subject to zero missed calibration rises. Ties favor fewer splits, then the predefined indicator order. Both Black controls receive the identical cutoff and partition search, including access to the four partition indicators even for the single-score Black model. The single-cutoff version is also reported for each score. The original Black rules and always up serve as fixed references.

1. Fit the cutoffs using January 2006 through December 2008 only. Report the selected and pooled rules on January 2009 through December 2011, including missed rises recovered, original correct declines retained and lost, and total hits.
2. Recalibrate the same procedure on January 2009 through December 2011, the period identified in the request. Count the original 151 misses individually. Results on these dates describe the calibration fit.
3. Apply the through-2011 profile, with the 2008 directional scores and the 2011 cutoffs fixed, on January 2012 through December 2014. Start the input series in October 2011 for rolling-feature warm-up. The later years have previously been used for a different V3 profile. They are chronologically separate from the fitting and selection of this particular rule. Report the result regardless of sign.

Only the calibration command scores the original estimation window as a fit. The normal prediction and evaluation entry points for a recall profile require forecast origins strictly after both base fitting and cutoff calibration. Each decision uses the frozen score and the ranked indicators available at the forecast origin. Recovered rises minus lost correct declines is the change in ordinary correct calls.

## Reproduce the results

From the repository root, install NumPy and run the offline replay. It refits the original V3 and both Black controls from the 2006–2008 inputs, refits both sets of recall cutoffs, checks each of the original 151 misses by date and verifies all 740 later forecasts. For the later check, the offline replay joins the October–December 2011 warm-up rows in the existing independent bundle to the 2012–2014 rows in the existing confirmation bundle. These inputs initialized some rolling features separately at their boundaries. The complete forecast CSV matches the SHA-256 of the continuous exchange reconstruction, including every origin, contract, label and model call. Each input route has its own recorded hashes. [Bundled input hashes](data/tx_direction/optimized_snapshot.json) · [Joined inputs and daily forecast hashes](reference/tx_direction_recall/replay_checksums.json)

```bash
python3 -m pip install numpy==2.3.5
python3 -m tests.replay_tx_direction_recall --out runs/recall_audit
```

Open `runs/recall_audit/missed_rises_2009_2011.csv` for the original call, the through-2008 forecast and the through-2011 calibration call on each of the 151 rises. The same directory includes both full 2009–2011 forecast files and `forward_forecasts_2012_2014.csv` with all later forecasts.

To download the source data and rebuild the inputs, use the exchange replay. It prepares the daily TX and TXO observations from the dated TAIFEX files, adds the dated TAIEX cash index closes, and independently rechecks every scored same-contract close against the futures reports. The second command repeats this operation from the populated cache. [TAIFEX source hashes for 2006–2011](reference/tx_direction_optimized_sources.json) · [TAIFEX source hashes for 2012–2014](reference/tx_direction_accuracy_sources.json) · [Cash-index queries and hashes](reference/tx_direction_cash_sources.json)

```bash
python3 -m tests.replay_tx_direction_recall --from-exchange --cache cache/tx-direction
python3 -m tests.replay_tx_direction_recall --from-exchange --cache cache/tx-direction --offline
```

To run the calibration, evaluation and one-date prediction directly, use fresh output directories. The prediction command uses only the features and market signals dated on or before the requested close. Add `--pooled` to `predict` for the single-cutoff variant.

```bash
python3 -m zipfile -e data/tx_direction/optimized_independent.zip runs/recall_inputs
python3 -m scripts.tx_direction_optimized predict --data runs/recall_inputs/test --profile reference/tx_direction_recall/through_2008_profile.json --as-of 2009-02-06
python3 -m scripts.tx_direction_optimized calibrate-recall --data runs/recall_inputs/test --profile reference/tx_direction_optimized/independent_profile.json --start 2009-01-01 --end 2011-12-31 --out runs/recall_fit
python3 -m scripts.tx_direction prepare --start 2011-10-01 --end 2014-12-31 --backend cpu --threads 4 --cache cache/tx-direction --out runs/recall_followup_inputs
python3 -m scripts.tx_direction_optimized signals --data runs/recall_followup_inputs --cache cache/tx-direction --out runs/recall_followup_signals
python3 -m scripts.tx_direction_optimized evaluate --data runs/recall_followup_inputs --signals runs/recall_followup_signals --profile runs/recall_fit/profile.json --start 2012-01-01 --end 2014-12-31 --out runs/recall_test
python3 -m scripts.tx_direction_optimized predict --data runs/recall_followup_inputs --signals runs/recall_followup_signals --profile runs/recall_fit/profile.json --as-of 2012-08-01
```
