# Frozen opening-trade pricing rule

The objective is to price asynchronous first trades of PHS calls and puts on a given date and delivery month. The common curve uses available calibration strikes and the previous regular session’s official closing smile. The last price of an opening calibration option may occur after the first trade of a reserved series. All statements refer to retrospective same-session cross-sectional pricing.

## Candidate family

For each date, expiry and strike fold, the native fitter estimates standard Black (one volatility) and the original one-event V3 separately on the eligible training strikes’ first trades, with the observed opening price of the deliverable HSI future. It also fits both models to the immediately preceding exchange session’s positive official option quotations in the allowable training buckets, using the actual official settlement of that same future. Previous marks cover at least eight strikes and both sides, within 0.12 absolute log-moneyness of that settlement. Prior marks can exist without a trade. If a previous fit is unavailable, use the current fit. Transport the prior parameters to today's observed future and remaining ACT/365 term. No reserved strike contributes to either surface.

Let the previous-day weight be a and the V3 price weight be w. The base price curve is a price mixture with weights (1−a) and a on the current and transported previous curves. Each curve mixes Black and V3 prices with respective weights (1−w) and w. Both calls and puts use exactly the same weights.

To represent non-simultaneous opening prints, compute the base curve at all 25 combinations of futures multipliers 0.990, 0.995, 1, 1.005 and 1.010 and diffusion-volatility multipliers 0.75, 0.875, 1, 1.125 and 1.25. The two volatility parameters scale together. Jump and intensity stay fixed. Use 64 quadrature nodes to integrate each V3 curve. Fit residuals at calibration strikes only to the central finite differences in futures and volatility, in units of one grid step. Calls and puts each receive half the total training weight within a slice. Use a two-dimensional least-squares regression with a penalty of 5% of each column's weighted squared norm. For an inactive dimension, fit only the active dimension. Cap the two fitted coefficients at two grid steps in absolute value, then multiply them by the corresponding global fractions. Bilinearly interpolate the four neighboring price scenarios. This convex mixture shares a single effective futures level across all strikes and both sides. Put–call parity holds at that effective level, which can differ from the observed futures open. It is an inferred input, not an observed time-matched trade.

## Selection before evaluation

The grid comprises five previous weights and five smile weights (0, 0.25, 0.50, 0.75, 1), crossed with three fractions (0, 0.5, 1) for each of the two fitted adjustments, for 225 distinct settings. Optimize the smaller of the two percentage RMSE reductions relative to standard Black, pooled by side across the four development folds. Ties favor the larger average reduction, then smaller futures fraction, volatility fraction, previous weight and smile weight, in that order.

| Rule | Previous weight | V3 price weight | Futures-adjustment fraction | Volatility-adjustment fraction |
|---|---:|---:|---:|---:|
| Optimized V3 opening price | 0.25 | 0.50 | 1.0 | 0.5 |
| Independently tuned Black-based control | 0.75 | 0 | 1.0 | 1.0 |
| Same settings, Black component only | 0.25 | 0 | 1.0 | 0.5 |
| Independently tuned V3 with the observed futures open fixed | 0 | 0.75 | 0 | 0.5 |

The standard Black and original V3 baselines retain the unadjusted observed futures open and the standard native calibration. The selected models and all controls use exactly the same held-out observations. On 986 calls and 923 puts in the January–March development folds the optimized rule reduced RMSE by 39.80% on calls and 41.04% on puts. This stage is for model selection only. [Evaluation design](hkex_opening_protocol.md) · [Numerical selection](../reference/hkex_opening/selection.json)
