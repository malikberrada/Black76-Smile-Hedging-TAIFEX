# Predicting both rises and declines in the following 504 TX movements

The V3 rule calibrated to follow the up-call frequency of the published single-signal Black 76 reference correctly predicted **188 of 276 rises and 73 of 228 declines**. Black correctly predicted **180 rises and 71 declines** on the same dates. V3 gained eight rises and two declines, improving overall accuracy from 49.80% to 51.79%. Each forecast concerns the next regular-session close of the monthly TX future held at the forecast origin. The window runs from 1 November 2024 through 30 November 2026. [Daily forecasts and closing prices](reference/tx_direction_sessions/subsequent_forecasts.csv)

| Rule on the same 504 movements | Correct rises / 276 | Correct declines / 228 | Total / 504 |
|---|---:|---:|---:|
| **V3 following the single-signal reference frequency** | **188** | **73** | **261** |
| Published Black 76, single signal | 180 | 71 | 251 |
| Published Black 76 with market context | 156 | 101 | 257 |
| Flat Black signal with the same new model and frequency search | 188 | 76 | 264 |
| Previous V3 mixture selected on the preceding 479 movements | 140 | 115 | 255 |
| Previous Black mixture given that same search | 134 | 128 | 262 |
| Always up | 276 | 0 | 276 |

Against the single-signal reference, V3 recovered 57 rises that Black missed and lost 49 that Black had called correctly. It recovered 42 declines and lost 40. A paired circular bootstrap using ten-session blocks gives a 95% interval of −2.98 to +7.14 percentage points for the overall accuracy difference of +1.98 points. The corresponding rise- and decline-recall intervals are −6.12 to +12.06 and −10.00 to +11.54 points. These descriptive intervals treat the rules as fixed. [Metrics and paired comparisons](reference/tx_direction_sessions/results.json)

Against Black with market context, the same V3 gained four correct forecasts overall, with 32 more rises and 28 fewer declines. Giving the flat Black signal the entire new selection procedure produced the same 188 correct rises and three additional correct declines. The stronger target across the two published controls required at least 181 correct rises and 102 correct declines simultaneously. None of the V3 settings in this study reached it.

## Fitting and chronological evaluation

Training used 1,779 nonflat movements from July 2017 through the last settled outcome on 30 October 2024. Ten successive validation periods from 2020 through October 2024 contributed 1,155 scored movements. Each validation fit used outcomes strictly earlier than its first forecast. Score coefficients, thresholds and frequency-control parameters were fixed before evaluating their respective versions. The 504-movement period had appeared in earlier studies, and the first version's aggregate results informed the decision to test the frequency rule. This is a historical reanalysis. [First score and thresholds](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/5cbb13d3e7e8e6131759c2c5b04e74b0e1dbd0ec) · [Frozen frequency settings](https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX/commit/8da9922b2f2eeadfa0273f7cfec13afbacc0faa4)

The V3 and flat Black challengers had the same feature groups, training windows, regularization, threshold choices and frequency adjustments. The V3 design used its smile-implied probability. The flat challenger used its flat-volatility Black probability in the corresponding features. Candidate inputs also covered futures price moves, the cash basis, the relative volume of calls and puts, closing quotes, the preceding night session and calendar terms. The V3 selection retained the group containing the option probability, futures returns, cash and option-market indicators. The flat selection also retained the group describing option activity. TAIFEX assigns an overnight session to the trading date of the following regular session. The additional features use trades and quotes through the origin close. [Fitted features and coefficients](reference/tx_direction_sessions/profile.json) · [TAIFEX session convention](https://www.taifex.com.tw/enl/eng3/futDailyMarketView)

For each group, three class-balanced ridge fits use up to 504, 1,008 and 2,520 settled movements. The standardized scores are averaged and ranked using the preceding 63 origin scores, with a contribution from the frozen training distribution. Validation selects the score components, the reference calls to include and the cutoff. The first V3 setting aimed at the single-signal reference scored 176 rises and 82 declines. The setting aimed at both published controls scored 169 and 93.

The frequency adjustment changes the cutoff according to the cumulative excess of V3 up calls over the chosen reference's up calls. It uses only the calls already issued and the current origin's signals. The primary setting adds 0.75 times the centered market-context Black call to the V3 score percentile. It starts with a cutoff of 0.40 and raises that cutoff by 0.04 per excess up call, lowering it by the same amount per missing up call. It allows a difference of six in either direction. Across the 504 scored origins V3 called 343 rises and Black called 337. The rules also issued a direction on 30 November 2026, whose following close falls outside the sample. The replay verifies the original Black calls by date and checks the outcome against the same delivery month's next regular last trade. [Frequency settings](reference/tx_direction_sessions/frequency.json) · [Implementation](scripts/tx_direction_frequency.py)

Two additional settings tracked the market-context Black frequency or the average of the two published Black frequencies. They scored 154 / 99 and 169 / 86 respectively. The replay includes both V3 settings, their flat challengers, the first fits and the preceding 479-movement study's selected rules. [All counts](reference/tx_direction_sessions/results.json)

## Reproduction

From the research branch, use Python 3.12 and a new output directory. The default replay refits the models from the pinned inputs, regenerates all calls, verifies the published benchmark and compares the daily ledger with its archived SHA-256.

```bash
python -m pip install numpy==2.3.5
python -m unittest tests.test_tx_direction_sessions
python -m tests.replay_tx_direction_sessions --out runs/tx_504
```

To download the dated futures, option and cash data, recompute the daily features, and verify the outcomes directly from the raw regular-session TX prices, use the source replay. Add `--offline` when the source cache is already populated.

```bash
python -m tests.replay_tx_direction_sessions --from-exchange --cache cache/tx-direction --out runs/tx_504_sources
```

To issue one archived forecast without reading any outcome file, specify its regular-session origin.

```bash
python -m scripts.tx_direction_frequency --as-of 2026-11-30
```

The primary output field is `smile_frequency_single_call`. For an extended period, supply the prepared `features.csv` and `market_signals.csv` directory with `--data` and its full session feature CSV with `--sessions`. Include the original warm-up from September 2024 and the history from deployment so the running count and trailing ranks can be reconstructed. The following command builds the session feature CSV from that directory's dated source manifest and populated raw cache.

```bash
python -m scripts.tx_session_signals --data runs/extended_tx --cache cache/tx-direction --out runs/extended_sessions.csv
```
