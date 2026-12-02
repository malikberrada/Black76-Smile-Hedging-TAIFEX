# V3 and the SVI smile on Hang Seng futures options

Optimized V3 preserved the earlier call advantage and reversed the put disadvantage against the fixed SVI opening-price benchmark. The comparison uses first daytime trades in HKEX PHS options on the same-month Hang Seng Index future. RMSE is in index points. A positive gain is the percentage reduction in V3 RMSE relative to its comparator.

## Native refits on Linux and Windows

| April–November 2026 | Observations | Linux V3 | Linux fixed SVI | Gain | Windows V3 | Windows fixed SVI | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calls | 573 | 32.80733 | 33.32018 | 1.5392% | 32.80733 | 33.32106 | 1.5418% |
| Puts | 580 | 36.30960 | 37.58793 | 3.4009% | 36.30960 | 37.58627 | 3.3967% |
| Pooled | 1,153 | 34.61342 | 35.53114 | 2.5829% | 34.61342 | 35.53067 | 2.5816% |

The eight months cover 161 trading sessions. Both runs used the same option keys and first-trade targets and selected the same January–February settings. The earlier V3 had RMSEs of 32.31304 on calls and 38.98312 on puts. The extension improves the balance between sides at the cost of part of the earlier call advantage. [Linux scores and monthly breakdown](../reference/hkex_two_sided/linux/april_november.json) · [Windows refit and replay](../reference/hkex_two_sided/windows/summary.json)

The fixed SVI benchmark fits a raw SVI curve to calibration strikes and uses the shared opening-price adjustment. For an equal-tuning control, SVI and V3 each received 55 candidate smile extensions. Each selected its own settings on 565 calls and 524 puts from January and February. Each model maximized the smaller of the call and put RMSE gains after pooling the four development folds. The original curve was eligible for each model. [SVI calibration](hkex_svi_method.md) · [Frozen protocol](hkex_two_sided_protocol.md) · [Selection and grid](../reference/hkex_two_sided/)

| Linux RMSE | Optimized V3 | Fixed SVI | SVI with V3 settings | Independently tuned SVI |
|---|---:|---:|---:|---:|
| Calls | 32.80733 | 33.32018 | 33.16859 | 32.87565 |
| Puts | 36.30960 | 37.58793 | 36.14737 | 36.16728 |
| Pooled | 34.61342 | 35.53114 | 34.69900 | 34.57065 |

Against independently tuned SVI, V3 led on calls by 0.21%. Tuned SVI had the lower RMSE on puts and pooled on both operating systems. The 95% paired interval for the pooled V3 gain against tuned SVI was −1.03% to +0.82%. Against fixed SVI, the corresponding intervals were −5.43% to +8.56% on calls, −3.63% to +10.18% on puts and **+0.52% to +5.06% pooled**. The calculation uses 5,000 paired resamples in five-session blocks within each of the three historical windows. [Intervals, MAE and monthly results](../reference/hkex_two_sided/linux/april_november.json)

The earlier April–November results motivated the put-side change. The new settings were selected on January–February strikes, frozen, and also checked on a separate March strike holdout. On the 133 March observations, V3 gained 3.95% on 51 calls, 14.32% on 82 puts and 12.07% pooled against fixed SVI. Other March strikes had contributed to the legacy opening methodology. Opening trades across instruments can occur at different times, so this measures cross-sectional first-trade pricing. [March results](../reference/hkex_two_sided/linux/march.json) · [Independent price checks by window](../reference/hkex_two_sided/linux/verification.json)

## Reproduce from a checkout

Run from the repository root on the branch containing this study. Use Python 3.12 and the pinned NumPy 2.3.5 and SciPy 1.17.0. A full refit also requires a C++17 compiler and CMake 3.22 or newer. For Windows, use the Visual Studio 2022 C++ build tools and a Windows SDK.

### PowerShell

With an existing Python 3.12 environment, set `$pythonV3` to its executable. An active virtual environment also works with `$pythonV3 = (Get-Command python).Source`. Set `$cache` to the existing repaired directory if it lives in another checkout.

```powershell
$pythonV3 = (Get-Command python).Source
$cache = Join-Path (Get-Location) 'cache\hkex-phs'
& $pythonV3 -m pip install -r research/hkex_opening_requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
& $pythonV3 -m scripts.hkex_cache_repair --cache $cache
if ($LASTEXITCODE -ne 0) { throw "HKEX report verification failed." }
& $pythonV3 -m scripts.reproduce_hkex_two_sided --cache $cache --work-root 'F:\v3'
if ($LASTEXITCODE -ne 0) { throw "Benchmark verification failed." }
```

The repair command reuses conforming files. It can restore the HTML wrapper of a changed HKEX download and accepts the result only if the entire file matches the original SHA-256. The 452 reports stay in the chosen cache. Use a short writable work root on your machine. The refit creates a fresh physical directory below it for CMake, MSBuild and all run outputs, which avoids reusing a relocated CMake cache and shortens FileTracker paths.

### Linux

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r research/hkex_opening_requirements.txt
python -m scripts.hkex_cache_repair
python -m scripts.reproduce_hkex_two_sided --work-root /tmp/v3
```

### Replay with a local curve archive or audit an existing run

The full native refit above uses only the pinned HKEX reports and source code. If you already have the reference archive, set its path below to replay its 500 pairs of V3 and SVI base curves without compiling C++. The runner verifies the coefficient SHA-256 and reads only the CSV member. The replay reconstructs the masked calibration panels from the local exchange reports, refits the smile extensions, prices the held-out observations and checks the results with a second solver. The reproduction runner uses the prepared cache offline.

```powershell
$archive = Join-Path $HOME 'Downloads\Reprise_V3_SVI_HKEX.zip'
& $pythonV3 -m scripts.reproduce_hkex_two_sided --reference-only --archive $archive --cache $cache
```

To audit a previous full or interrupted refit that wrote all four evaluation windows, run this from the updated checkout. Supply the existing study root that contains both the source and `runs/hkex_two_sided`. The `--cache` option accepts the same existing cache in both modes.

```powershell
& $pythonV3 -m scripts.reproduce_hkex_two_sided --audit-run 'F:\v3\v3-EXISTING' --cache $cache --archive $archive
```

Each audit prints the path to a new `runs/reprise-*/synthese.json` under the selected study root. The `native` section records the independent local refit, its selected settings check and its actual historical baseline differences. With `--archive`, the `reference` section records the archived-curve replay. Without that option its status is `not_requested`. The full native April–November scores are in `recalibrage_local.json` and the replay scores in `reference/april_november.json` beside the summary.

The original historical RMSE tolerance is `1e-7` point. On Windows the largest absolute fixed-SVI refit discrepancy was 0.001658 point on puts. The audit verified the native prices and recorded `native.historical_baselines_match_1e_7 = false`. With the archived base curves, the same Windows environment verified all 1,286 observations (March included) and passed the historical check. Its largest April–November RMSE difference from Linux across five models and three groups was approximately `2.13e-14` point. [Windows archived-curve scores](../reference/hkex_two_sided/windows/archived_curve_replay.json) · [Coefficient, code and panel hashes](../reference/hkex_two_sided/replay/manifest.json)

Run the dataset-independent checks with the same Python interpreter.

```sh
python -m unittest tests.test_hkex_phs tests.test_hkex_opening tests.test_hkex_svi tests.test_hkex_two_sided tests.test_hkex_two_sided_reproduction
```
