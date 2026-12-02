# V3 for Taiwan index options and Hang Seng futures options

**V3 outperformed Black 76 on held-out TAIEX options (TXO) in both June 2025 and October 2026.** Across the two reserved months, V3 reduced pricing root mean squared error (RMSE) by **73.78%** on 3,532 option observations and one-session hedging RMSE by **5.74%** on 1,266 hedges before transaction costs.

Black 76 fits one volatility per trading session and expiry. The V3 pricing model allows a single event to move the futures price and change its volatility, producing a smile across strikes. At each close, the V3 hedge uses that fitted smile, recent moves in the expiry-matched TX future and hedge errors already observed on calibration strikes. [Model and evaluation method](METHOD.md)

## Hang Seng futures-option pricing

**Optimized V3 outperformed standard Black 76 in pricing options on Hang Seng Index futures.** On 1,153 held-out observations of first daytime trades in HKEX PHS options from April through November 2026, V3 reduced pooled pricing RMSE by **47.41%**, from **65.82 to 34.61 index points**. The reduction was **45.11% on 573 calls** and **49.08% on 580 puts**. V3 had lower RMSE on each side in all eight months. [Direct comparison with Black 76](research/hkex_two_sided_results.md#pricing-against-standard-black-76)

**V3 versus the SVI smile.** On 1,153 held-out first-trade observations from April through November 2026, optimized V3 reduced RMSE against the fixed SVI benchmark on both calls and puts. The Linux refit gave reductions of **1.54% on 573 calls, 3.40% on 580 puts and 2.58% pooled**. An independent Windows refit gave the same rounded gains. With 55 settings available to each model, V3 retained a small lead on calls and independently tuned SVI led on puts and overall. These eight months had also been used to assess the earlier model. [Scores, uncertainty and cross-platform reproduction](research/hkex_two_sided_results.md)

**Earlier V3 opening rule.** On a new April–June 2026 confirmation for HKEX PHS options on same-month Hang Seng futures, the model reduced first-trade pricing RMSE by **42.23% on 220 calls and 42.05% on 150 puts** relative to standard Black 76. On the earlier September–November panel it reduced RMSE by **47.42% on calls and 47.14% on puts**. Both sides improved in every evaluated month. The model estimates a common effective futures level from other strikes’ opening trades. With the same opening adjustments, a Black-only control was slightly better on the earlier panel’s calls. [Results, controls and reproduction](research/hkex_opening_results.md)

**Original V3.** On the earlier 448 observations, original V3 reduced pooled opening-trade pricing RMSE by **7.95%**, from 70.0980 to 64.5228 index points. Put RMSE improved by 18.92% and call RMSE increased by 8.68%. Against official closing marks on the same contracts, RMSE fell by **66.29%**. [Original results and reproduction](research/hkex_phs_results.md)

## Taiwan index-option results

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

## Reproduce the reserved months from TAIFEX

On Windows, install Git, Python 3.12, CMake 3.22 or later and the Visual Studio x64 C++ build tools. For a CUDA run, install the CUDA Toolkit with NVCC and Visual Studio integration. Architecture `86` targets the RTX 3090. The launcher builds the C++17 engine. The Python code uses the standard library.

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
