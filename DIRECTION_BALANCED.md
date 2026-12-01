# V3 directional forecasts with equal weight for rises and falls

The first historical TX direction test produced 274 correct calls out of 504 against 228 for the raw Black 76 rule. Its 0.5 probability threshold called only two declines, both incorrectly. This follow-up targets classification of **both** signs. The primary quantity is balanced accuracy, the mean of up and down recall. Ordinary accuracy, both recalls, predicted up/down counts and the constant-direction controls are reported alongside it.

## Historical replication and recent reanalysis

| Analysis | Development | Test | Role |
|---|---|---|---|
| Earlier historical replication | July 2017 through December 2019 | January 2020 through October 2022 | Separate test era ending before the first directional study’s development period |
| Recent reanalysis | November 2022 through October 2024 | November 2024 through November 2026 | The 504-session test had already been scored for the first rule |

The earlier specification is fitted exclusively to observations whose outcomes were available by December 2019. No recent directional coefficients enter the early forecast. The recent specification is refitted independently on its own development observations. The motivation for this follow-up came from the first study’s class imbalance. Both analyses are retrospective. Some market windows had also been used for separate option studies. [Original directional protocol](DIRECTION.md)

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
