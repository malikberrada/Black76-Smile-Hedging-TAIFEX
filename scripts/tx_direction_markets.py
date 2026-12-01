"""Read the TAIEX cash close and same-session TXO quotes for TX direction forecasts."""
import hashlib
import json
import math
import time
from bisect import bisect_left
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from scripts import market, tx_direction as original, tx_direction_data as data


SIGNALS = ("date", "contract", "cash_close", "wing_imbalance", "volume_imbalance")
CASH_PINS = data.ROOT / "reference" / "tx_direction_cash_sources.json"


def cash_report(raw, first, last):
    """Hash just the dated cash closes used from the provider's historical daily report."""
    report = json.loads(raw)
    if report.get("status") != 200 or not report.get("data"):
        raise ValueError(f"No FinMind TAIEX daily closes for {first} through {last}")
    closes = {}
    for row in report["data"]:
        day = date.fromisoformat(row["date"]).isoformat()
        value = Decimal(str(row["close"]))
        if (row["stock_id"] != "TAIEX" or not first <= day <= last or day in closes
                or not value.is_finite() or value <= 0 or value != value.quantize(Decimal("0.01"))):
            raise ValueError(f"Invalid TAIEX cash close at {day}")
        closes[day] = format(value, ".2f")
    series = "".join(f"{day},{closes[day]}\n" for day in sorted(closes))
    return closes, hashlib.sha256(series.encode("ascii")).hexdigest()


def load_cash(cache, first, last, offline):
    query = dict(dataset="TaiwanStockPrice", data_id="TAIEX", start_date=first, end_date=last)
    url = "https://api.finmindtrade.com/api/v4/data?" + urlencode(query)
    name = f"taiex_{first}_{last}.json"
    path = cache / name
    pins = json.loads(CASH_PINS.read_bytes()) if CASH_PINS.is_file() else {}

    def validate(raw):
        closes, digest = cash_report(raw, first, last)
        if name in pins and digest != pins[name]["sha256"]:
            raise ValueError(f"TAIEX cash-close checksum differs for {name}")
        return closes, {name: {"url": url, "sha256": digest, "sessions": len(closes),
                               "hash_scope": "sorted_iso_date_and_two_decimal_close"}}

    if path.is_file():
        return validate(path.read_bytes())
    if offline:
        raise FileNotFoundError(path)
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "TX-direction research"}), timeout=45) as response:
                raw = response.read()
            break
        except HTTPError as exc:
            if exc.code < 500 or attempt == 2:
                raise
            time.sleep(2 ** attempt)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    result = validate(raw)
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as stream:
        stream.write(raw)
    Path(stream.name).replace(path)
    return result


def interpolated_mid(quotes, target):
    strikes = sorted(quotes)
    right = bisect_left(strikes, target)
    if right < len(strikes) and strikes[right] == target:
        return quotes[strikes[right]]
    if right == 0 or right == len(strikes):
        return None
    low, high = strikes[right-1], strikes[right]
    return quotes[low] + (quotes[high] - quotes[low]) * (target-low) / (high-low)


def imbalance(call, put):
    return (call - put) / (call + put) if call is not None and put is not None and call + put > 0 else None


def option_signals(path, observations, volumes, wings):
    for row in market.rows(path):
        if row["contract"] != "TXO" or row["trading session"].lower() != "regular":
            continue
        day = row["date"].replace("/", "-")
        series, side = row["contract month(week)"], row["call/put"]
        if day not in observations or "/" in series or side not in ("Call", "Put"):
            continue
        volumes[day][side] += market.number(row["volume"]) or 0
        origin = observations[day]
        if series != origin["contract"]:
            continue
        strike = market.number(row["strike price"])
        if not strike or strike <= 0 or abs(math.log(strike / float(origin["close"]))) > 0.10:
            continue
        bid, ask = market.number(row["best bid"]), market.number(row["best ask"])
        if market.inside_quote(bid, ask):
            mid = (bid + ask) * 0.5
            book = wings[day][side]
            if strike in book and book[strike] != mid:
                raise ValueError(f"Conflicting TXO quote for {day} {series} {strike} {side}")
            book[strike] = mid


def build_signals(folder, cache, out, offline):
    base = original.records(folder / "features.csv")
    observations = {row["date"]: row for row in base}
    if not observations or len(observations) != len(base):
        raise ValueError("Expected one observation per regular TX session")
    manifest = json.loads((folder / "sources.json").read_bytes())
    volumes = defaultdict(lambda: {"Call": 0.0, "Put": 0.0})
    wings = defaultdict(lambda: {"Call": {}, "Put": {}})
    for name, pin in sorted(manifest.items()):
        if name.startswith("options_"):
            path = cache / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
                raise ValueError(f"Official TXO file differs from prepared data at {name}")
            option_signals(path, observations, volumes, wings)
    first = min(observations)[:7] + "-01"
    cash, sources = load_cash(cache, first, max(observations), offline)
    signals = []
    for day, origin in sorted(observations.items()):
        future = float(origin["close"])
        call = interpolated_mid(wings[day]["Call"], future * 1.025)
        put = interpolated_mid(wings[day]["Put"], future * 0.975)
        wing = imbalance(call, put)
        volume = imbalance(volumes[day]["Call"], volumes[day]["Put"])
        signals.append(dict(date=day, contract=origin["contract"], cash_close=cash.get(day, ""),
                            wing_imbalance="" if wing is None else format(wing, ".15g"),
                            volume_imbalance="" if volume is None else format(volume, ".15g")))
    data.dump_csv(out / "market_signals.csv", SIGNALS, signals)
    data.dump_json(out / "cash_sources.json", sources)
