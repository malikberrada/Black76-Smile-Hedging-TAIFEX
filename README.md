# V3 for TAIEX option pricing, hedging and TX futures direction

**V3 outperformed Black 76 on held-out TAIEX options (TXO) in both June 2025 and October 2026.** Across the two reserved months, V3 reduced pricing root mean squared error (RMSE) by **73.78%** on 3,532 option observations and one-session hedging RMSE by **5.74%** on 1,266 hedges before transaction costs.

Black 76 fits one volatility per trading session and expiry. The V3 pricing model allows a single event to move the futures price and change its volatility, producing a smile across strikes. At each close, the V3 hedge uses that fitted smile, recent moves in the expiry-matched TX future and hedge errors already observed on calibration strikes. [Model and evaluation method](METHOD.md)

## Held-out option pricing and hedging results

**Pricing.** RMSE measures the distance in index points between model prices and observed bid–ask midpoints. Each test strike was set aside before estimating the forward or calibrating either model. The 3,532 observations cover 828 distinct option contracts.

| Reserved month | Option observations | Black 76 RMSE | V3 RMSE | RMSE reduction |
|---|---:|---:|---:|---:|
| June 2025 | 573 | 33.9426 | 8.9953 | 73.50% |
| October 2026 | 2,959 | 47.0434 | 12.3215 | 73.81% |
| **Pooled** | **3,532** | **45.1770** | **11.8455** | **73.78%** |

**Hedging.** Each strategy hedges the same option with the same monthly TX future from one regular-session close to the next. The rule and coefficients were fixed before the two historical months were scored. The stated criterion was a lower hedging RMSE than the flat-volatility Black 76 delta in **each** month.

| Reserved month | Scored hedges | Black 76 RMSE | V3 RMSE | RMSE reduction |
|---|---:|---:|---:|---:|
| June 2025 | 241 | 23.5442 | 23.0366 | 2.16% |
| October 2026 | 1,025 | 112.0835 | 105.6025 | 5.78% |
| **Pooled** | **1,266** | **101.3743** | **95.5511** | **5.74%** |

The hedges span 37 close-to-close intervals. Both tables pool squared errors across individual observations. The hedge uses a 2% annual financing rate and closing bid–ask midpoints. The daily data do not establish that the option and futures quotes were simultaneous or executable at those midpoints. [Full-precision RTX 3090 results](reference/reserved_rtx3090.json) · [Month selection](reference/hedge_preselection_v3.json) · [Frozen V3 rule](reference/hedge_freeze_v3.json)

## Forecasting the next TX futures close

In the 504-movement November 2024–November 2026 reanalysis, the V3 rule tracking the single-signal Black 76 reference’s frequency of up calls correctly predicted **188 rises and 73 declines**, against **180 and 71** for that reference. V3 gained ten forecasts overall. The published Black control with market context scored 156 / 101. A flat Black signal with the same new selection procedure scored 188 / 76. [Daily comparisons, uncertainty and reproduction commands](DIRECTION_504.md)

V3 also forecasts whether the last trade of a monthly TX future will be higher or lower at the next regular-session close. Each observation follows the same delivery month across the two closes. The model uses the option smile and daily futures prices.

### Directional accuracy against optimized Black 76

**V3 made more correct calls than accuracy-tuned Black 76 in each of four periods.** On the separate 2009–2011 test it scored 401 of 745, against 387 for Black 76 and 393 for a Black 76 system offered the same cash and options data. Over all four periods it scored **1,401 of 2,535 (55.27%)**, compared with **1,344 (53.02%)** and **1,377 (54.32%)** for the two Black controls. Both systems used the same validation dates, accuracy objective and four threshold choices.

| Period | Moves | V3 correct | Accuracy-tuned Black 76 | Black 76 with the same additional inputs | Always up |
|---|---:|---:|---:|---:|---:|
| Jan 2009–Dec 2011, reserved | 745 | **401** | 387 | 393 | 417 |
| Jan 2015–Jun 2017, reanalysis | 601 | **342** | 323 | 333 | 318 |
| Jan 2020–Oct 2022, reanalysis | 685 | **375** | 364 | 373 | 378 |
| Nov 2024–Nov 2026, reanalysis | 504 | **283** | 270 | 278 | 276 |

The reserved difference versus accuracy-tuned Black was +1.88 percentage points (95% paired interval −3.76 to +7.38). The always-up rule led V3 on that period. In 2024–2026 the winning V3 specification used the TXO call/put volume imbalance alone. The three reanalyses had already informed method development. [Fitted rules, daily forecasts, intervals and commands to download or replay the data](DIRECTION_OPTIMIZED.md)

### Correct rises and declines relative to both Black controls

On the same 3,275 historical TX movements, the rise-preserving setting made **1,011 correct up calls and 720 correct down calls**. The two published Black 76 controls scored 903 / 716 and 960 / 705. V3 gained 51 rises and four declines versus the stronger published count for each direction. It caught 25 fewer rises and 75 more declines than the previous two-sided V3. With the same rise-preserving optimization and the smile replaced by flat Black probabilities, the new Black challenger scored 997 / 689. On a separate 479-move check with parameters fixed in 2019, V3 scored 135 / 110 versus the strongest published counts of 139 / 127. [Profiles, period results, uncertainty and reproduction commands](DIRECTION_JOINT.md)

On the additional 479 moves, selecting a mixture of the smile and flat scores on those outcomes raised balanced V3 from 126 / 113 to **141 correct rises and 128 correct declines**. The two published Black controls scored 118 / 127 and 139 / 117. A Black challenger given the same new search scored 140 / 129, tying V3 at 269 correct calls. On the following 504 moves, the locked V3 scored 140 / 115 versus 180 / 71 and 156 / 101 for the two published controls. The double lead was specific to the selection window. [Calibration, subsequent forecasts and reproduction commands](DIRECTION_REFRESH.md)

### Forecasting both rises and declines

Across five historical periods, the two-sided V3 called 1,036 of 1,799 rises and 645 of 1,476 declines correctly. It recorded 1,681 correct forecasts, versus 1,619 and 1,665 for the two Black controls optimized on the identical criterion, and 1,799 for always up. Its pooled balanced accuracy was 50.64%. On 2012–2014 it caught 153 declines in 330, compared with two for the earlier rise-focused policy. A second variant keeps every original up call and uses the two-sided score to confirm bearish calls. On that same period it caught 323 rises and 82 declines, with 405 correct forecasts against 354 and 396 for the equally adjusted Black controls. [Performance in each direction, additional window and reproduction commands](DIRECTION_TWO_SIDED.md)

### Recovering the 151 missed rises

On the 745 moves in 2009–2011, V3 originally missed 151 rises. A rule fitted through 2008 recovered **146 of those 151** and kept six correct declines, for 418 correct calls versus 417 for always up. Recalibrating on 2009–2011 itself recovered **all 151** and kept four correct declines. On the later 2012–2014 period, that recalibrated rule identified 406 of 410 rises and two of 330 declines. Its 408 correct calls compare with 382 for the original V3, 410 for always up and 410 and 413 for the two equally recalibrated Black controls. [Results, dated calls and reproduction commands](DIRECTION_RISE_RECALL.md)

### Earlier V3 accuracy study

**V3 made 62 more correct forecasts than the published calibrated Black 76 rule across 1,790 moves.** The model's decision threshold was selected on earlier validation quarters. The accuracy-tuned Black 76 control uses the same threshold search as V3.

| Test period | V3 correct | Published calibrated Black 76 | Accuracy-tuned Black 76 | Always up |
|---|---:|---:|---:|---:|
| Jan 2015–Jun 2017, separate historical test | **317 / 601** | 295 | 323 | 318 |
| Jan 2020–Oct 2022, reanalysis | **378 / 685** | 358 | 364 | 378 |
| Nov 2024–Nov 2026, reanalysis | **275 / 504** | 255 | 270 | 276 |

On the separate historical test, V3 gained 22 correct calls over the published Black control and trailed the accuracy-tuned Black control by six. The 95% interval for the improvement over the published control includes zero in every period. V3 identified 120 of 818 declines across all three samples. [Full results, daily forecasts and reproduction commands](DIRECTION_ACCURACY.md)

### Giving up and down moves equal weight

The equal-class V3 model gives rises and declines the same weight during fitting. Its primary measure is balanced accuracy.

| Test period | Scored moves | V3 correct | Raw Black 76 correct | Calibrated Black 76 correct | Always up correct | V3 balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Jan 2020–Oct 2022, separate historical test | 685 | 356 (51.97%) | 307 (44.82%) | 358 (52.26%) | 378 (55.18%) | 51.95% |
| Nov 2024–Nov 2026, exploratory reanalysis | 504 | 262 (51.98%) | 228 (45.24%) | 255 (50.60%) | 276 (54.76%) | 52.04% |

**V3 outperformed the raw Black 76 directional rule by 7.15 and 6.75 percentage points in ordinary accuracy.** The raw rule calls a decline every day because its risk-neutral probability of a rise is below 50%. V3 identified 159 of 307 declines in the earlier test and 120 of 228 in the recent reanalysis. Balanced accuracy averages the fractions of actual rises and actual declines called correctly. Its 95% paired interval against the raw rule includes zero in each period. The calibrated Black 76 control led V3 by two correct calls in the separate test, and the always-up rule had higher ordinary accuracy in both periods. [Directional results, daily forecasts and reproduction commands](DIRECTION_BALANCED.md) · [Initial directional experiment](DIRECTION.md)

## Reproduce the reserved months from TAIFEX

On Windows, install Git, Python 3.12, CMake 3.22 or later and the Visual Studio x64 C++ build tools. For a CUDA run, install the CUDA Toolkit with NVCC and Visual Studio integration. Architecture `86` targets the RTX 3090. The launcher builds the C++17 engine. The option pricing and hedging commands below use the Python standard library. The directional study also uses NumPy.

From PowerShell, clone the repository, verify the frozen research files and download the 13 official inputs. The download requires neither a GPU nor an API key.

```powershell
git clone https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX.git
cd Black76-Smile-Hedging-TAIFEX
py -3.12 -m tests.verify_lock
py -3.12 -m scripts.fetch_taifex --sample reserved --cache .\cache\taifex
```

Run V3 from those downloaded files, compare the results with the archived RTX 3090 run, then independently reconstruct the positions and realized hedge errors.

```powershell
py -3.12 .\run.py run --backend cuda --arch 86 --hedge-version 3 --sample reserved --source taifex --offline --cache .\cache\taifex --out .\runs\reserved_cuda
py -3.12 -m tests.verify_results --sample reserved --run .\runs\reserved_cuda
py -3.12 -m tests.replay_hedge_v3 --run .\runs\reserved_cuda --quotes .\cache\taifex
```

The results check expects 3,532 price observations, 1,266 scored hedges and two monthly hedging wins. It checks monthly and pooled RMSEs to an absolute tolerance of 0.0001 index points. The independent replay also checks every issued position, including positions for which a next-close error could not be scored.

Each run writes to a fresh output directory. To repeat it, choose a new `--out` path and pass that path to the verification commands, or omit `--out` to use the timestamped path printed at startup. The launcher displays the seven stages, elapsed time and an estimated time remaining when available. To follow a running job from a second PowerShell in the repository root, use the same output path.

```powershell
py -3.12 .\run.py status --out .\runs\reserved_cuda --watch
```

## Replay offline on a Linux CPU

From the repository root, use Python 3.12 and a C++17 compiler. The launcher uses CMake 3.22 or later when available and also supports a direct GNU C++ build with OpenMP. The bundled archives contain the regular-session quotes and expiry dates needed for the calculation.

```bash
python3 -m tests.verify_lock
python3 run.py check --backend cpu
python3 run.py run --backend cpu --hedge-version 3 --sample reserved --source bundled --offline --out runs/reserved_cpu
python3 -m tests.verify_results --sample reserved --run runs/reserved_cpu
python3 -m tests.replay_hedge_v3 --run runs/reserved_cpu --quotes cache/bundled-hedge_reserved
```

## Download the V3 datasets

The downloader checks the SHA-256 digest of each raw quote CSV, the series and expiry dates extracted from each settlement calendar, and the CSV projection used by the study. It reuses valid cached files. The `--list` flag prints dated source URLs and expected digests, and `--offline` verifies an existing download. [Data sources and attribution](data/NOTICE.md)

| `--sample` | Purpose | Distinct source files | Source manifest |
|---|---|---:|---|
| `reserved` | June 2025 and October 2026, set aside for evaluation | 13 | [Reserved months](reference/hedge_reserved_sources.json) |
| `training-v3` | 26 months used to estimate the V3 hedge coefficients, ending 31 October 2024 | 180 | [Training months](reference/hedge_training_v3_sources.json) |
| `reference` | 4–29 November 2024, April 2025 and 2–27 November 2026, known during design | 16 | [Reference windows](reference/sources.json) |
| `confirmation` | May 2025 and September 2026, also known during design | 13 | [Control windows](reference/hedge_confirmation_sources.json) |
| `all` | All seven evaluation windows, including the two reserved months | 42 | Union of `reference`, `confirmation` and `reserved` |

To list the exact sources for the primary result and check a local copy after downloading it, run the following commands.

```bash
python3 -m scripts.fetch_taifex --sample reserved --list
python3 -m scripts.fetch_taifex --sample reserved --cache cache/taifex
python3 -m scripts.fetch_taifex --sample reserved --cache cache/taifex --offline
```

### Refit the V3 hedge and reproduce all seven windows

The primary run uses the published V3 coefficients. To estimate them from the original training data, download the training and evaluation samples into the same cache. The evaluation command below reads the profile produced by the training command.

```powershell
py -3.12 -m scripts.fetch_taifex --sample training-v3 --cache .\cache\taifex
py -3.12 -m scripts.fetch_taifex --sample all --cache .\cache\taifex
py -3.12 .\run.py train-hedge --backend cuda --arch 86 --hedge-version 3 --source taifex --offline --cache .\cache\taifex --out .\runs\train_v3
py -3.12 .\run.py run --backend cuda --arch 86 --hedge-version 3 --sample all --source taifex --offline --cache .\cache\taifex --hedge-profile .\runs\train_v3\hedge_profile.json --out .\runs\all_cuda
py -3.12 -m tests.verify_results --sample all --run .\runs\all_cuda
```

The seven-window calculation covers 10,499 held-out price observations and 3,295 scored hedges. Five windows were known during V3 development. June 2025 and October 2026 provide the reserved historical evaluation reported above. [Seven-window results](reference/all_months_summary.json) · [Published V3 coefficients](reference/hedge_profile.json)

## Run outputs

| File in the run directory | Contents |
|---|---|
| `sources.json` | Input filenames, source URLs and hashes |
| `panel.tsv`, `predictions.csv` | Quotes, calibration and test assignments, and model prices |
| `pricing_by_expiry.csv` | Pricing results by session and expiry |
| `hedge_profile.json`, `hedge_factors.csv` | V3 coefficients used in the run and inputs to the hedge calculation |
| `hedge_positions.csv` | Hedge ratios determined at each eligible close |
| `hedges.csv`, `hedging_by_day.csv` | Scored close-to-close hedge errors and results grouped by starting date |
| `summary.json` | Counts, pricing and hedging metrics, numerical audit and computing backend |
| `status.json`, `progress.log` | Current progress and the run history |

In `summary.json`, the pricing table uses `pricing.all.black.rmse` and `pricing.all.model.rmse`. The hedge table uses `hedging.all.rmse.black` and `hedging.all.rmse.optimized`. The `by_period` entries give the monthly figures.
