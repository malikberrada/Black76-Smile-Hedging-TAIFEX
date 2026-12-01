# Forecasting the next regular-session TX close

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
