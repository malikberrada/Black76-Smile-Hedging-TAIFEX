# Refreshing V3 for the 479 additional TX movements

In the previously published November 2022–October 2024 window, the stronger of the two Black controls caught 139 of 273 rises and 127 of 206 declines. This historical reanalysis targeted at least 140 correct rises and 128 correct declines on exactly those movements.

## Results

The V3 mixture selected on these 479 movements correctly classified **141 rises and 128 declines**, a gain of 15 correct forecasts in each direction over the earlier balanced V3. Its margin over the stronger of the two published Black counts for each direction was **two rises and one decline**. The selection used the observed outcomes to choose the score specifications, mixture weight and threshold. The version selected entirely through October 2022 scored 112 / 120. [Initial fitting protocol and frozen 2022 profile](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/482a219189f66c3b3e46be3f38e381517be7386c)

| Directional rule | Correct rises / 273 | Correct declines / 206 | Total / 479 |
|---|---:|---:|---:|
| Previous balanced V3 | 126 | 113 | 239 |
| Published Black, single signal | 118 | 127 | 245 |
| Published Black, market context | 139 | 117 | 256 |
| V3 mixture selected through October 2022 | 112 | 120 | 232 |
| **V3 mixture selected on the 479** | **141** | **128** | **269 (56.16%)** |
| Black with the same mixture and threshold search | 140 | 129 | 269 (56.16%) |
| Flat score alone, original training quantile | 140 | 128 | 268 |
| Always up | 273 | 0 | 273 |

The selected V3 score gives 12.5% weight to the smile score and 87.5% to the flat score. The components were fitted through October 2022 using 252 and 1,260 movements respectively. Both use the price-reversal feature group. The final cutoff is −0.0682503 in standardized score units. Compared with the flat score at its original threshold, the mixture changes 21 calls, recovering six rises and five declines while losing five rises and five declines. After giving the Black challenger the same freedom to adjust its threshold, V3 gains one rise and loses one decline. The total number of hits ties. [Profiles frozen before the next evaluation](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/9b2820e08aa4a75544b0f336a38209f81016f247)

### Following 504 movements

For November 2024 through November 2026 the model made a forecast at each regular close with the selected coefficients, weight and threshold fixed. The two published Black controls in this table are the original profiles used for this later window. Both had finished training by its first forecast.

| Directional rule | Correct rises / 276 | Correct declines / 228 | Total / 504 |
|---|---:|---:|---:|
| **V3 selected on the 479** | **140** | **115** | **255 (50.60%)** |
| Published Black, single signal | 180 | 71 | 251 |
| Published Black, market context | 156 | 101 | 257 |
| Black with the same mixture and threshold search | 134 | 128 | 262 |
| V3 mixture selected through October 2022 | 149 | 120 | 269 |
| Previous balanced V3 | 171 | 89 | 260 |
| Always up | 276 | 0 | 276 |

V3 kept the lead on declines and trailed both published controls on rises. Keeping the two 2019 Black profiles fixed across both windows gives 116 / 126 and 144 / 120 on the later period. The earlier five-period study used a different balanced V3 profile for this later window. Substituting the new mixture only for this last window would give 938 correct rises and 762 correct declines over the original five, compared with 903 / 716 and 960 / 705 for the original Black controls. [Five-period study](DIRECTION_JOINT.md)

Paired ten-session block resampling gives descriptive 95% intervals of −6.74 to +7.14 percentage points for the rise-recall margin and −10.95 to +9.52 points for the decline-recall margin on the 479. These intervals treat the chosen models as fixed. They omit the effect of selecting them on these outcomes. On the later 504, the corresponding intervals are −24.19 to −6.30 and −3.10 to +15.35 points. Each resample compares with the stronger published control for each class. These are historical replays. The later market history appeared in earlier studies of other rules. [Full counts, paired transitions and forecast hashes](reference/tx_direction_refresh/results.json)

## Fitting and model selection

The initial fit used 1,300 movements settled from July 2017 through October 2022. Each validation block between January 2020 and October 2022 used coefficients fitted only to movements settled before its first forecast. Both models received the same futures prices, calendar, cash basis, option volumes and wing quotes. V3 also used the smile probability, its change and its difference from the flat Black probability. The matched Black challenger used its own flat probability in every signal and interaction.

Each candidate used class-balanced ridge regression. Twelve feature groups, three training windows (252, 630 or 1,260 movements), two penalties (0.15 and 1.0) and eleven training score quantiles (0.40 to 0.65) gave 792 candidates per model. The selection maximized the smaller of the two class-recall gains, measuring each against the stronger of the two published Black counts for that class. Ties favored the sum of the gains, then total hits and model simplicity. [Score definitions and selection rules](scripts/tx_direction_refresh.py)

The first V3 selected on the six earlier validation blocks scored 116 / 118 on the 479. Quarterly refits using only outcomes settled before deployment scored 60 / 163. Selecting a single smile specification on all 479 scored 130 / 122. Applying that last selection to the flat model gave 140 / 128. These results motivated two further experiments.

* The first experiment fitted a correction from the difference between smile and flat inputs, with a smaller correction for stronger flat signals. Across three sets of terms, four correction sizes, two confidence bands and the flat prediction, the selection retained the flat prediction. An exploratory monthly TXO volume and quote-pressure rule selected on earlier folds also missed the target.
* The second experiment combined two scores, each standardized by its training standard deviation. Both models used the strongest flat score as their first component. V3 added the strongest smile score. The Black challenger could add the best flat score from a different feature group, fitting window or penalty. A preliminary check examined four positive weights and five threshold offsets. The final search for both models used six weights (0, 0.125, 0.25, 0.5, 0.75 and 1) and all midpoints between distinct calibration scores. One profile selected the mixture entirely from the six earlier folds. The other selected the two components, weight and cutoff on the 479. Both kept the component coefficients and scales fitted through October 2022.

The target window also had two flat moves and one last origin with no eligible later close inside the window. The independent raw-price check matches the date, delivery month and both regular-session last trades for all 983 scored movements across the two windows.

## Reproduction

From the project root, replay both windows from the pinned bundled inputs. The command refits the profiles, verifies each original daily benchmark and compares the reconstructed ledgers and aggregate results with the published checksums. The output directory must be new.

```bash
python3 -m pip install numpy==2.3.5
python3 -m tests.replay_tx_direction_refresh --out runs/refresh_replay
```

To redownload the historical TX, TXO and cash reports, rebuild both panels and verify the next regular close directly against the TAIFEX futures files, use the source replay. Add `--offline` to replay a populated cache. The two routes reproduce identical daily ledgers.

```bash
python3 -m tests.replay_tx_direction_refresh --from-exchange --cache cache/tx-direction --out runs/refresh_sources
```

To refit from the two archived panels, select the mixture on the additional window, then issue a single prediction using only information available at its close, run the following commands. Omitting `--selection-data` produces the profile selected entirely through October 2022. The forecasting command rejects origins on or before the last selection outcome. The standalone commands display the 2019 controls carried in the profile. The study replay also scores the originally published period-specific Black controls.

```bash
python3 -m zipfile -e data/tx_direction/optimized_early.zip runs/refresh_early
python3 -m zipfile -e data/tx_direction/optimized_recent.zip runs/refresh_recent
python3 -m scripts.tx_direction_optimized fit-refresh --data runs/refresh_early --selection-data runs/refresh_recent/train --out runs/refresh_fit
python3 -m scripts.tx_direction_optimized predict --data runs/refresh_recent/test --profile runs/refresh_fit/profile.json --as-of 2026-11-30
python3 -m scripts.tx_direction_optimized evaluate --data runs/refresh_recent/test --profile runs/refresh_fit/profile.json --out runs/refresh_later
```
