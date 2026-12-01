# TAIFEX market data

The Taiwan Futures Exchange (TAIFEX) publishes daily quotes for TAIEX options (TXO) and TAIEX futures (TX), along with final settlement dates. Taiwan’s government open-data portal lists the two quote datasets under the Open Government Data License, version 1.0, and names the Securities and Futures Bureau of the Financial Supervisory Commission as the providing agency. [Options dataset](https://data.gov.tw/en/datasets/11320) · [Futures dataset](https://data.gov.tw/en/datasets/11319) · [Data license](https://data.gov.tw/en/license)

The dated quote files come from the exchange’s historical market reports. When a quote export omits the contract expiry date, the study takes the series-to-expiry mapping from the official settlement calendar. Settlement prices do not enter the calibration. [Historical option quotes](https://www.taifex.com.tw/enl/eng3/optDailyMarketView) · [Historical futures quotes](https://www.taifex.com.tw/enl/eng3/futDailyMarketView) · [Settlement calendar](https://www.taifex.com.tw/enl/eng5/optIndxFSP)

## Download the underlying records

From the repository root, list the exact URLs and SHA-256 digests, download the 13 source files for the reserved months, and verify the local copy offline.

```bash
python3 -m scripts.fetch_taifex --sample reserved --list
python3 -m scripts.fetch_taifex --sample reserved --cache cache/taifex
python3 -m scripts.fetch_taifex --sample reserved --cache cache/taifex --offline
```

The reserved sample comprises six TXO quote files, six TX quote files and one settlement calendar. Use `--sample training-v3` to retrieve the 26 months used to estimate the hedge coefficients. [Reserved source manifest](../reference/hedge_reserved_sources.json) · [Training source manifest](../reference/hedge_training_v3_sources.json) · [Commands for every V3 sample](../README.md#download-the-v3-datasets)

## What the archives contain

The study archives retain the product, session, trading date, contract series, strike, call/put indicator, closing bid and ask, and contract date where supplied. The quote files retain regular-session records. The compact calendar files contain series and expiry dates. The study author produced the data transformations, model estimates and performance measurements.

| Input | SHA-256 check |
|---|---|
| Official quote CSV | Digest of the downloaded bytes |
| Official settlement calendar | Digest of the sorted series and expiry dates, independent of HTML layout. The `raw_sha256` field also records the original response digest. |
| Study CSV | Digest of the projected regular-session quotes or calendar entries |
| Bundled ZIP | Each `snapshot.json` records the archive digest, the digest for every member and the corresponding source file. The offline runner verifies these when loading the data. |

## TX directional observations

The January 2015–June 2017 directional confirmation uses 454 distinct dated inputs, including the January 2012–December 2014 development reports and a warm-up before the test. The commands rebuild both samples from the official downloads. [Confirmation source manifest](../reference/tx_direction_accuracy_sources.json) · [Rebuild and verify both samples](../DIRECTION_ACCURACY.md#reproduction)

The directional study uses last trades from regular-session monthly TX futures. Its daily files record the selected delivery month, closing price, features computed from futures and TXO quotes available for that session, and the outcome at the next regular close. The data also use the TX open, high, low and trading volume to construct or validate daily bars. The recent study's daily inputs are bundled. The earlier study's inputs are rebuilt from the exchange reports and checked against published hashes. Each study stores features and outcomes in separate files for development and evaluation. The manifest lists the dated source URLs and SHA-256 digests for the 766 official inputs used in the 2017–2026 datasets. [Source manifest](../reference/tx_direction_sources.json) · [2017–2022 dataset checksums](tx_direction/early_snapshot.json) · [2022–2026 dataset checksums](tx_direction/snapshot.json) · [Reproduction commands](../DIRECTION_BALANCED.md#reproduction)

The updated directional study adds 2006–2011 TAIFEX observations, market-wide TXO call and put volumes, and dated TAIEX cash closes. The cash observations are supplied by FinMind's TaiwanStockPrice dataset for TAIEX. The government portal identifies the official underlying index dataset and its Open Government Data License. Four compressed daily-input archives include all fitting and test observations required by the offline replay. [Official historical cash-index dataset](https://data.gov.tw/en/datasets/11755) · [FinMind queries](../reference/tx_direction_cash_sources.json) · [TAIFEX sources for 2006–2011](../reference/tx_direction_optimized_sources.json) · [Rebuild from both providers](../DIRECTION_OPTIMIZED.md#reproduce-the-study)

The 504-movement comparison also uses the preceding TX and TXO night session assigned to each regular trading date. The archive contains two daily tables derived from the published TX and TXO prices, closing quotes and volumes. Its two parts cover development and the subsequent forecast window. The source replay rebuilds both tables from the dated reports. [Checksums](tx_direction/session_signals.json) · [Data fields and reproduction](../DIRECTION_504.md)
