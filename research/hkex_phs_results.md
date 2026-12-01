# V3 on options on Hang Seng Index futures

V3 reduced opening-trade pricing RMSE in each of the three held-out months and by **7.95% overall**, from **70.0980 to 64.5228 index points**. The test covered **448 observations of 45 distinct option series on 59 trading sessions**, September through November 2026. These are HKEX European PHS options. Exercise delivers a position in the Hang Seng Index futures contract of the same contract month. The multiplier is HK$50 per index point. [HKEX product specification](https://www.hkex.com.hk/-/media/HKEX-Market/Products/Listed-Derivatives/Equity-Index/Hang-Seng-Index-%28HSI%29/oof/HKEX_HSI-OOF_factsheet_en.pdf)

## Prices of actual opening trades

The target is the first reported daytime trade in each option. The futures input is the same-month HSI future’s daytime opening trade. Both models are fitted to the same calibration strikes on that date and expiry. Standard Black 76 fits one volatility by minimizing squared price error across those strikes. V3 fits its existing one-event law. Both use undiscounted futures-style option quotes because HKEX settles changes in the option premium through daily variation margin. Errors below are in index points. [Example option report](https://www.hkex.com.hk/eng/stat/dmstat/dayrpt/phso260901.htm) and [matched futures report](https://www.hkex.com.hk/eng/stat/dmstat/dayrpt/hsif260901.htm)

| Validation period | Held-out observations | Black 76 RMSE | V3 RMSE | Reduction |
|---|---:|---:|---:|---:|
| September 2026 | 130 | 61.1988 | 54.9402 | 10.23% |
| October 2026 | 169 | 78.7450 | 74.9258 | 4.85% |
| November 2026 | 149 | 66.8834 | 59.3006 | 11.34% |
| **Pooled** | **448** | **70.0980** | **64.5228** | **7.95%** |

Pooled opening-trade mean absolute error fell from 47.7688 to 38.3069 points. A paired moving-block bootstrap over exchange trading dates gives a 95% interval of **4.35% to 12.79%** for the pooled RMSE reduction. The bootstrap uses circular blocks of five consecutive scheduled sessions and 5,000 draws, holding the fitted models and the agreed sample fixed.

| Option side | Observations | Black 76 opening RMSE | V3 opening RMSE | Black 76 closing RMSE | V3 closing RMSE |
|---|---:|---:|---:|---:|---:|
| Calls | 177 | 67.1418 | 72.9682 | 12.8542 | 6.9554 |
| Puts | 271 | 71.9634 | 58.3505 | 25.8481 | 7.5233 |

**Puts account for the opening-trade improvement.** Their RMSE fell by 18.92%. Call RMSE increased by 8.68%. Across strikes, the two instruments’ first trades can occur at different times. The reports give each day's opening price without a per-trade timestamp. The result measures same-session cross-sectional pricing on this product.

## Official closing quotations

For the same 448 observations, both models were recalibrated to the training options’ official closing quotation prices (OQP), using the corresponding future’s official settlement price. The target for each held-out option is its HKEX official closing quotation. This is a separate comparison to exchange marks. The daytime report identifies the OQP separately from its transaction fields.

| Validation period | Observations | Black 76 RMSE | V3 RMSE | Reduction |
|---|---:|---:|---:|---:|
| September 2026 | 130 | 19.3642 | 7.8967 | 59.22% |
| October 2026 | 169 | 22.8616 | 7.0951 | 68.97% |
| November 2026 | 149 | 22.1697 | 6.9935 | 68.45% |
| **Pooled** | **448** | **21.6665** | **7.3042** | **66.29%** |

The paired 95% bootstrap interval for closing RMSE reduction is **61.27% to 71.70%**. Closing mean absolute error fell from 17.1829 to 5.7656 points.

## Optimization and holdout

The protocol assigned whole strikes, including both calls and puts, by a fixed hash of contract month and strike. The test strikes were excluded for that contract month on every date. Each option was joined to its delivery future by month. Both its opening trade and its closing mark had to be available, together with an opening trade, a settlement and positive regular-session volume in the matching future. The two models used the same observations.

On 43 scheduled July–August development sessions, 39 sessions and 51 eligible date–expiry pairs supplied 642 calibration prices and 287 separate selection prices. Each candidate retained a specified fraction of the difference between fitted V3 and flat Black variances and the same fraction of the V3 jump. The event intensity stayed fixed at its calibration estimate. Full retention achieved the lowest selection RMSE.

| Retention | 0 (fitted Black) | 0.25 | 0.50 | 0.75 | 1 (original V3) |
|---|---:|---:|---:|---:|---:|
| Opening RMSE on development selection strikes | 59.6830 | 59.4274 | 57.8564 | 55.4012 | **53.4005** |

The chosen coefficient **1.0** means that the original V3 pricing law carried over at full strength. The global choice was locked before acquisition of the three validation months. Both models still calibrate each day's ordinary parameters on its available training strikes. Of 63 scheduled validation sessions, 59 contributed eligible observations across 80 date–expiry pairs. Another 30 date–expiry pairs with candidate observations failed the minimum coverage rule. The calibration used 1,307 observations and scored 448 separate observations. The rules require at least eight distinct training strikes covering both sides and at least two scoring strikes, a maturity of 5–60 days, and absolute log-moneyness at most 0.12. Counts of every filter and full subgroup metrics are archived. [Frozen protocol](hkex_phs_protocol.md) · [Development selection](../reference/hkex_phs/selection.json) · [Validation results](../reference/hkex_phs/validation.json)

## Reproduce the study

Run these commands from the repository root on the study branch. The first two download all **212 official HKEX reports**, check their SHA-256 digests, build the C++ fitter and write the local panels and predictions under `runs/hkex_phs/`. Development reproduces the global selection. Validation loads the archived selection and re-estimates each surface on its calibration strikes.

```sh
python -m scripts.hkex_phs development --backend cpu
python -m scripts.hkex_phs validation --backend cpu
python -m tests.verify_hkex_results
python -m unittest tests.test_hkex_phs
```

Use Python 3.10+ and a C++17 compiler. On Windows, use CMake 3.22+ with a compatible C++ toolchain. On Linux a direct g++/OpenMP build is also supported. On a configured RTX 3090, the compute option is `--backend cuda --arch 86`. The published numbers were reproduced on CPU.

Each source manifest lists the URL prefix and the dated filename and hash of every report. Save the unmodified reports in `cache/hkex-phs/` for future replays. Add `--offline` to both pricing commands once the cache is complete. A missing archived report or changed source digest stops a pinned replay. The repository contains code, source hashes and aggregate results. The numbered exchange reports remain downloadable subject to HKEX archive availability. [Development sources](../reference/hkex_phs/development_sources.json) · [Validation sources](../reference/hkex_phs/validation_sources.json)

The independent audit reads regular-session fields directly from the raw reports, checks the contract-month join and the strike assignment, and computes both RMSE and MAE from the original C++ prices. Its largest difference from the published 64-node metrics was below 0.000004 index points. A second CPU run using two threads reproduced the complete JSON results of the eight-thread run.
