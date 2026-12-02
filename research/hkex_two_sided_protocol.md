# A two-sided opening-price comparison with frozen SVI

The primary target is the first daytime PHS option trade. The underlying is the HSI future of the same contract month. The existing eight-month benchmark has already been scored. Its put disadvantage motivated this experiment. The unchanged reference is the shared-adjustment SVI procedure at commit `8b37a37`.

## Development and evaluation

Use only January and February 2026 opening targets to select the new rule. Use the four original strike folds with bucket 0 excluded completely, including the prior-session calibration. Maximize the smaller relative RMSE improvement on calls and puts against fixed SVI. Break ties by average improvement and simpler settings. Select a control starting from the SVI smile using the same candidate grid and objective.

Freeze both settings before evaluating March bucket 0 or recalculating April–November with the extension. March bucket 0 provides an additional strike holdout following the new training period. Earlier research used other March strikes to develop the legacy opening procedures. April–November bucket 0 must reproduce the original 1,153 option keys and the original V3 and SVI RMSEs. Report the two periods separately, including results that miss the objective.

## Pricing

Retain the common effective future, volatility adjustment and Black component of the earlier comparison. Calibrate a regularized extension of the V3 smile using only eligible current opening trades and the same prior-session information. One curve prices calls and puts together. Candidate replacement curves have nonnegative terminal probabilities and the same futures mean. The candidate grid includes the original curve. Retain a positive share of the original smile in every V3 candidate. Check the original reference, the selected SVI control and a control giving SVI exactly the new V3 settings.

Global settings are selected on held-out development strikes. Daily fitting and any weighting of near-the-money, in-the-money or out-of-the-money observations use calibration strikes only. Both sides of a held-out strike remain hidden across all dates for its delivery month. Measure RMSE, MAE and paired 95% intervals for the relative RMSE reduction using 5,000 circular five-session block resamples, seed 7605, preserving window boundaries. A positive gain favors the optimized V3. Individual first trades across strikes or the future can occur at different times. Closing quotations are a separate target.
