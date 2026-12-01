# Improved opening-trade pricing for PHS calls and puts

The optimized V3 opening rule reduced pricing RMSE relative to standard Black 76 on **calls and puts in each of six evaluated months**. The primary historical confirmation used 370 withheld April–June 2026 observations that had never been scored in this project. The second comparison revisited the same 448 September–November 2026 observations that had revealed a call-pricing disadvantage. All observations are first reported daytime trades of HKEX European PHS options, exercisable into the same-month Hang Seng futures contract. Prices and errors are in index points. [HKEX specification](https://www.hkex.com.hk/-/media/HKEX-Market/Products/Listed-Derivatives/Equity-Index/Hang-Seng-Index-%28HSI%29/oof/HKEX_HSI-OOF_factsheet_en.pdf) · [Example PHS report](https://www.hkex.com.hk/eng/stat/dmstat/dayrpt/phso260401.htm) · [Matched futures report](https://www.hkex.com.hk/eng/stat/dmstat/dayrpt/hsif260401.htm)

## Reserved-strike results

| Period | Side | Observations | Standard Black 76 RMSE | Original V3 RMSE | Optimized V3 RMSE | Reduction vs standard Black | Paired 95% interval for reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| April–June, new confirmation | Calls | 220 | 48.8714 | 44.6936 | **28.2350** | **42.23%** | 24.03% to 54.40% |
| April–June, new confirmation | Puts | 150 | 72.0372 | 62.2573 | **41.7437** | **42.05%** | 32.89% to 52.63% |
| September–November, earlier panel | Calls | 177 | 67.1418 | 72.9682 | **35.3052** | **47.42%** | 40.41% to 57.05% |
| September–November, earlier panel | Puts | 271 | 71.9634 | 58.3505 | **38.0430** | **47.14%** | 40.06% to 55.69% |

The new panel covers 41 option series over 59 sessions. The earlier panel covers 45 series over 59 sessions. Each has 80 eligible date–expiry pairs. The frozen rule also reduced mean absolute error on each side in both periods. The intervals use paired circular blocks of five exchange sessions with 5,000 resamples, conditional on the selected rule.

| Month | Calls | Call RMSE reduction vs standard Black | Puts | Put RMSE reduction vs standard Black |
|---|---:|---:|---:|---:|
| April | 56 | 42.91% | 35 | 38.17% |
| May | 67 | 25.23% | 43 | 47.81% |
| June | 97 | 49.41% | 72 | 40.59% |
| September | 53 | 54.95% | 77 | 59.26% |
| October | 67 | 46.00% | 102 | 44.34% |
| November | 57 | 45.37% | 92 | 43.24% |

## Contribution of the opening adjustment

The previous day's closing smile supplies 25% of the base curve. The remaining 75% comes from the current calibration strikes' opening trades. Within each curve the rule gives half the price weight to the original V3 smile and half to fitted Black. For each date and expiry, the opening prices of the training options estimate a **single effective futures level** shared by calls and puts, within 1% of the observed futures open, and a common volatility adjustment. Standard Black 76 fits one volatility per date and expiry at the observed future. The opening trades of different instruments can occur at different times and the daily data do not identify the future at each option's exact execution time. This measures cross-sectional prices of first trades. Simultaneous fair values and trading profits require separate evidence.

| Period | Side | Optimized V3 | Black-based control, independently tuned | Black component, same global settings | V3 with observed future fixed, independently tuned |
|---|---|---:|---:|---:|---:|
| April–June | Calls | 28.2350 | 29.1918 | 28.6124 | 44.2536 |
| April–June | Puts | 41.7437 | 49.6199 | 50.2548 | 63.1499 |
| September–November | Calls | 35.3052 | 42.3443 | **35.0046** | 70.8255 |
| September–November | Puts | 38.0430 | 42.4883 | 46.5226 | 59.2561 |

All three controls were specified before evaluation. The independently tuned Black-based control uses the same historic marks and current training information, with its own best parameters under the same two-sided selection objective. The matched-settings control removes the V3 component and independently re-estimates each surface’s corrections on its training strikes. The optimized rule beats the independently tuned control on both sides in both pooled periods. Its RMSE reductions against that control were 3.28% on new-panel calls and 15.87% on new-panel puts. The corresponding 95% intervals were −1.75% to 9.28% and 11.46% to 25.16%. On earlier-panel calls the matched-settings Black control is 0.30 points better than optimized V3. Holding the observed futures open fixed also leaves the earlier-panel call error above standard Black. The large call gains against standard Black therefore depend materially on correcting for differences between opening trades.

## Calibration and validation

The design committed to the evaluation months, strike holdout and separate call and put success criteria before model selection. January–March development used four disjoint held-out strike folds, 986 calls and 923 puts. Each strike and its opposite side stayed out of its fold’s calibration at all current and previous dates. The objective maximized the smaller of call and put RMSE improvements among a grid of 225 settings that included flat-volatility controls. Both evaluated periods use bucket 0 for scoring and buckets 1–4 for daily fitting. The 448 earlier observations were already known as a benchmark and were excluded from model selection. The historical confirmation postdates all development observations. [Evaluation protocol](hkex_opening_protocol.md) · [Locked pricing rule and weights](hkex_opening_method.md) · [Development selection](../reference/hkex_opening/selection.json)

## Reproduction

From the branch root, use Python 3.12 and a C++17 toolchain. Windows uses CMake 3.22+ with a configured compiler. The reference runs used the CPU.

```sh
python -m pip install -r research/hkex_opening_requirements.txt
python -m scripts.hkex_opening develop --backend cpu
python -m scripts.hkex_opening confirm --backend cpu
python -m scripts.hkex_opening repeat --backend cpu
python -m tests.verify_hkex_opening confirm
python -m tests.verify_hkex_opening repeat
python -m unittest tests.test_hkex_phs tests.test_hkex_opening
```

The commands fetch and pin 368 distinct HKEX reports, including the preceding session for each window. Keep the original files in `cache/hkex-phs/` for later use with `--offline`. Each run writes source hashes, masked calibration panels, native law exports, held-out predictions or the development grid, and summary metrics under `runs/hkex_opening/`. Exchange reports and individual trades are kept locally. The scalar audit checks the raw opening and prior-closing fields, the deliverable futures month, the past-date relation, and the strike masks. It reprices every scored observation and all four adjusted curves with 32-node quadrature, independently of the 64-node selection and evaluation code. [Confirmation results](../reference/hkex_opening/confirm_results.json) · [Earlier-panel results](../reference/hkex_opening/repeat_results.json) · [Source manifests](../reference/hkex_opening/)
