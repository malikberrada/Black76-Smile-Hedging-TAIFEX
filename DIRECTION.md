# Forecasting the next regular-session TX close

The initial directional regression below detected no declines in its 504-session test. The subsequent equal-class V3 model was assessed in a separate 685-session historical period and re-evaluated on the original 504 sessions. [Equal-class forecasts of TX rises and declines](DIRECTION_BALANCED.md)

## Results of the frozen directional forecast

V3 called 274 of 504 next-session moves correctly (54.37%) in November 2024–November 2026. The raw Black 76 rule called 228 correctly (45.24%). The paired difference was +9.13 percentage points, with a ten-session block-bootstrap 95% interval of +1.19 to +17.26 points. V3 called 502 rises and two declines. Both decline calls were wrong. The always-up rule and the empirical Black comparator each called 276 moves correctly (54.76%).

| Rule | Correct / 504 | Accuracy | Up recall | Down recall | Balanced accuracy | Brier score |
|---|---:|---:|---:|---:|---:|---:|
| V3 directional regression | 274 | 54.37% | 99.28% | 0.00% | 49.64% | 0.24813 |
| Raw Black 76 | 228 | 45.24% | 0.00% | 100.00% | 50.00% | 0.25033 |
| Empirically calibrated Black | 276 | 54.76% | 100.00% | 0.00% | 50.00% | 0.24900 |
| Raw V3 pricing probability | 273 | 54.17% | 92.75% | 7.46% | 50.10% | 0.25275 |
| Training up frequency | 276 | 54.76% | 100.00% | 0.00% | 50.00% | 0.24823 |
| Always up | 276 | 54.76% | 100.00% | 0.00% | 50.00% | — |
| Previous same-contract direction | 251 | 49.80% | 53.99% | 44.74% | 49.36% | — |

There were 276 rises and 228 declines. Every eligible origin produced a call and every completed test interval had a nonflat outcome. The 30 November 2026 origin has no next close in the evaluation window. Of the scored forecasts, 481 used the fitted option slice and 23 used trailing volatility. In June 2025, V3 called 15 of 21 moves correctly against six for Black. In October 2026, V3 called six of 19 against 13 for Black. Monthly counts follow the starting date of each forecast, including transitions across month-end. [Code and fitted coefficients frozen before scoring](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/ff79ef2c1ad8e77ec6522f60462d8b6da7e47cad) · [Full results](reference/tx_direction_results.json) · [Dated forecasts](reference/tx_direction_forecasts.csv) · [Equal-class follow-up](DIRECTION_BALANCED.md)

## Protocol fixed before scoring

The target is the direction of the **last traded price of an outright monthly TAIEX futures contract (TX)** from one regular-session close to the next. There is one forecast per date. On days 1–10 the forecast uses the current delivery month. From day 11 it uses the following delivery month. The origin fixes the contract for both prices. The label uses the next observed regular trading session, including across a weekend or holiday. A missing next mark is recorded and a zero move is counted separately. All models are scored on the same nonflat observations. [TAIFEX daily futures report](https://www.taifex.com.tw/enl/eng3/futDailyMarketReport)

The development period is 1 November 2022 through 31 October 2024. The historical test covers every available regular session from 1 November 2024 through 30 November 2026. The test preparation starts on 1 September 2024 to provide 20 prior sessions for the first forecast. No label crossing into the test period enters training. The test dates include windows examined previously for option pricing and hedging. This experiment uses a different target and freezes the directional specification and coefficients before computing its test scores.

## Probabilities and optimization

Let $h=1/252$ and let $\sigma_B$ be the flat Black 76 volatility estimated at the origin using the same-expiry TXO calibration strikes. Under the zero-drift lognormal futures pricing law, the expected future level equals the current level and the risk-neutral probability of a strictly positive change is $\Phi(-\sigma_B\sqrt{h}/2)$. Thus the conventional 0.5 classification threshold calls a decline for every positive volatility. Black 76 supplies a pricing distribution. Its probability can be compared numerically with realized signs, while an empirical directional forecast requires estimation against observed moves. [Black (1976)](https://doi.org/10.1016/0304-405X(76)90024-6)

The V3 input is the one-session probability of an up move implied by its fitted one-event law. The calculation projects the current expiry’s parameters onto one session, starting from the observed TX level in relative units. Conditional on an event at $s$, the log return has variance $v=\sigma_0^2s+\sigma_1^2(h-s)$ and mean $\log(1+j)-\lambda js-v/2$. The no-event case uses $s=h$ and omits the jump term. The solver integrates the probability across the no-event atom and 12 Gauss–Legendre nodes. The original pricing engine estimates the parameters from held-in TXO strikes. If the selected expiry has no eligible option slice, both pricing laws use the trailing same-contract volatility over up to 20 session returns, with at least five valid returns. The initial fallback is 20% annualized volatility. The ledger identifies the volatility source.

A ridge logistic regression converts observable signals into an estimated real-world probability. The candidate sets are nested.

| Set | Inputs available when the regular-session report for the origin is available |
|---|---|
| Smile | Log odds of the V3 probability, log flat volatility relative to 25%, and log parity forward divided by the TX last price, expressed in daily-volatility units |
| Smile and daily bar | The smile set plus the position of the last trade within the daily range, the open-to-close return and the preceding-close-to-open return |
| Full | All preceding inputs plus same-contract five- and twenty-session returns and the next delivery month’s log price relative to the selected contract |

The return and curve features use contemporaneous flat volatility for scaling. The multiday returns also divide by the square root of the session count. Scaled features are clipped to five daily-volatility units. Unavailable lagged returns or curve spreads contribute zero. The intraday range position runs from −1 to +1. The features contain only information dated through the origin. The origin is defined after the regular-session data become available.

The fit minimizes average logistic loss plus half the ridge strength times the sum of the squared standardized feature coefficients. The intercept is unpenalized. The grid uses penalties 0.005, 0.05 and 0.5. Four expanding training prefixes precede validation quarters beginning in November 2023, February 2024, May 2024 and August 2024. Each prefix uses only labels realized strictly before its validation quarter. Predictions from the four quarters are pooled. Selection maximizes balanced accuracy, the average of up and down recall, then minimizes log loss and favors stronger shrinkage in a tie. The selected specification is refitted through the development cutoff. The classification threshold is 0.5 throughout.

The controls are the Black 76 probability, an empirically calibrated logistic regression on Black 76 log odds using the same folds and ridge grid, the raw V3 pricing probability, the fixed training up frequency, an always-up rule and the last known sign of the selected contract. Persistence uses the training-majority sign after an unchanged or unavailable preceding move.

## Evaluation criteria

The primary comparison is the proportion of correct directions against raw Black 76 on the full test period. Balanced accuracy, up and down recall, Brier score and log loss distinguish class imbalance from useful discrimination or probability calibration. Paired accuracy differences use the identical scored sessions. Percentile 95% intervals use 5,000 paired circular block-bootstrap samples, ten consecutive sessions per block and seed 7603. Individual months and stronger controls are reported even if they outperform the extension. The experiment measures forecast errors and does not simulate order execution or trading returns.

## Reproduction

The numerical environment used for the reference fit is Python 3.12 and NumPy 2.3.5. The compact daily dataset contains a dated feature file and a separate outcome file for each sample. This command checks their SHA-256 digests, refits the models, reconstructs the predictions, and compares model selection, counts and scores with the published references.

```bash
python3 -m pip install numpy==2.3.5
python3 -m unittest tests.test_tx_direction
python3 -m tests.replay_tx_direction
```

To reproduce the daily features from the exchange reports, run the following from the repository root. The two preparation commands download every dated CSV and settlement calendar they need, verify the applicable source digests, and fit the option slices with the existing C++ engine. They share a cache. On a subsequent run, add `--offline` to each preparation command to require the cached files. Choose fresh output directories when repeating a command.

```bash
python3 -m scripts.tx_direction prepare --start 2022-11-01 --end 2024-10-31 --backend cpu --cache cache/tx-direction --out runs/tx_dir_train
python3 -m scripts.tx_direction fit --data runs/tx_dir_train --out runs/tx_dir_fit
python3 -m scripts.tx_direction prepare --start 2024-09-01 --end 2026-11-30 --backend cpu --cache cache/tx-direction --out runs/tx_dir_test
python3 -m scripts.tx_direction evaluate --data runs/tx_dir_test --profile runs/tx_dir_fit/profile.json --out runs/tx_dir_score
python3 -m tests.replay_tx_direction --raw-cache cache/tx-direction
```

The raw audit independently reconstructs the signed change from the two official last trades of the origin contract and compares every scored date and price. `forecasts.csv` records the contract, both closes, direction, probability and baseline calls. `summary.json` reports monthly and pooled results. On Windows use `py -3.12` wherever the commands above use `python3`. For CUDA calibration on an RTX 3090, pass `--backend cuda --arch 86` to `prepare`. The reference directional results use the CPU backend.

To issue a forecast from a single observation, use the frozen profile and the features available at that close. The `predict` command works without the outcomes file. For a newer origin, prepare a period ending on that date with at least 20 preceding regular sessions for the lagged inputs.

```bash
python3 -m scripts.tx_direction predict --as-of 2026-11-30 --data runs/tx_dir_test --profile reference/tx_direction_profile.json
```
