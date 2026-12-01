# Forecasting both rises and declines of the TX future

A forecast at the regular close follows the same TX delivery month to its next regular close. This study selects V3 for its ability to call moves in both directions. The earlier rule recovered 151 historical rises after fitting on those same dates and retained four correct declines. On the following three years it recognized two declines in 330. [Earlier rise-recovery study](DIRECTION_RISE_RECALL.md)

## Fit and evaluation protocol

For each candidate, pool predictions from the chronological validation folds and count the fraction of rises caught, U, and the fraction of declines caught, D. Maximize their harmonic mean, 2UD/(U+D), with a score of zero when either class is entirely missed. Exact ties favor the higher smaller recall, more correct forecasts, fewer features, higher covariance shrinkage and a score quantile closer to the median, in that order. The remaining ties follow the published search order.

At every fold, fit a shrinkage linear discriminant on observations whose next close was already known before validation began. Both classes receive equal weight when estimating the score. Test score cutoffs from the 30th to the 60th training percentile in increments of five percentile points. Shrinkage is 0.5 or 0.9. Scores and cutoffs are rounded to 12 decimals and a tie gives an up forecast. Refit the selected specification once on its full development window. All three models use the identical validation calendar, objective, shrinkage options and percentile grid.

V3 and the matched Black control have the same twelve market feature groups, including a group using only the model's own option score. V3 supplies the rank of its smile-implied up signal, and Black supplies the rank of its own up probability. The single-signal Black control receives its own score alone. Available market inputs include the cash–futures basis, put/call wing premiums and trading volumes, intraday and overnight movements, momentum and the futures curve. Two additional inputs measure the cash index return and its difference from the same-contract TX return over the preceding session, each divided by current daily volatility. A delivery roll suppresses this second reading, and missing cash resets the consecutive-session calculation. Each input is ranked against up to 20 preceding sessions. [Feature groups and selection code](scripts/tx_direction_two_sided.py)

| Fitting window | Later scoring window | Validation folds |
|---|---|---:|
| Jan 2006–Dec 2008 | Jan 2009–Dec 2011 | 6 |
| Jan 2009–Dec 2011 | Jan 2012–Dec 2014 | 6 |
| Jan 2012–Dec 2014 | Jan 2015–Jun 2017 | 6 |
| Jul 2017–Dec 2019 | Jan 2020–Oct 2022 | 6 |
| Nov 2022–Oct 2024 | Nov 2024–Nov 2026 | 4 |

The first two scoring windows address the earlier rise-recovery study directly. The additional three windows measure performance across the other historical periods in the repository. Each fit uses strictly earlier data. Results from other models on these periods were already known when designing this study. Report all five windows, outcomes in each direction, total hits, both equally optimized Black controls and always up. For 2009–2011, also recount individually the 151 rises missed by the original V3 and the original 135 correct declines. Use regular-session reports and the existing verified inputs. For 2012–2014, prepend October–December 2011 to the existing 2012–2014 input series for rank warm-up. Price changes used for scoring are confined to their scoring window.

## A second signal for the original down calls

The two-sided model lost some rises that the original accuracy model had already identified in 2009–2011. This follow-up keeps every original up call. For an original down call, switch to up only when the independently fitted two-sided score exceeds a calibration threshold. Set that threshold to the lowest value that retains at least two thirds of the original correct declines in the calibration period. For n such declines this is the ordered score at rank ceil(2n/3), counting from one. Ties keep the original down call. With zero correct declines to calibrate, keep the original decisions. The fraction was a design choice and is fixed for all three models and all periods.

Keep the original V3 and the two original Black scores fitted through 2008 throughout this check. On 2009–2011, use the second scores and thresholds fitted through 2008. On 2012–2014, use the second scores and thresholds fitted through 2011. Since earlier comparisons on both windows motivated this second rule, also score the identical through-2011 profiles on July 2017–December 2019. This additional window did not enter either through-2011 fit or the choice of the two-thirds threshold. Those market data were used to train a different model for 2020. Use April–June 2017 for rank warm-up and report the additional window regardless of performance. Both Black controls receive the same confirmation and protection rule.
