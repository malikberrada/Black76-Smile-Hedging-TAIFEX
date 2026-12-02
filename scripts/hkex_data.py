"""HKEX regular-session PHS options and their deliverable HSI futures."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import html
import math
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPORT_ROOT = "https://www.hkex.com.hk/eng/stat/dmstat/dayrpt/"
TITLES = {"phso": "HANG SENG INDEX FUTURES OPTIONS", "hsif": "HANG SENG INDEX FUTURES"}
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
EXPIRIES = {d[:7]: date.fromisoformat(d) for d in (
    "2026-01-16", "2026-02-20", "2026-03-20", "2026-04-17", "2026-05-15", "2026-06-18",
    "2026-07-17", "2026-08-21", "2026-09-18", "2026-10-16", "2026-11-20",
    "2026-12-18", "2027-01-15")}
WINDOWS = {"opening_training": (date(2026, 1, 1), date(2026, 3, 31)),
           "opening_confirmation": (date(2026, 4, 1), date(2026, 6, 30)),
           "development": (date(2026, 7, 1), date(2026, 8, 31)),
           "validation": (date(2026, 9, 1), date(2026, 11, 30))}
HOLIDAYS = {date.fromisoformat(d) for d in (
    "2026-01-01", "2026-02-17", "2026-02-18", "2026-02-19", "2026-04-03",
    "2026-04-06", "2026-04-07", "2026-05-01", "2026-05-25", "2026-06-19",
    "2026-07-01", "2026-10-01", "2026-10-19")}
MATCH_MONTH = re.compile(r"([A-Z]{3})-(\d{2})")
DATE_FIELD = re.compile(r"(\d{1,2}) ([A-Z]{3}) (20\d{2}),", re.ASCII)


def days_in(phase):
    day, last = WINDOWS[phase]
    while day <= last:
        if day.weekday() < 5 and day not in HOLIDAYS:
            yield day
        day += timedelta(days=1)


def previous_session(day):
    day -= timedelta(days=1)
    while day.weekday() >= 5 or day in HOLIDAYS:
        day -= timedelta(days=1)
    return day


def filename(product, day):
    return product + day.strftime("%y%m%d") + ".htm"


def report_body(raw, product, day):
    page = raw.decode("latin1")
    title = re.search(r"<title>([^<]+)</title>", page, re.I)
    expected = TITLES[product] + " DAILY MARKET REPORT"
    if not title or title[1].strip().upper() != expected:
        raise ValueError(f"{product} {day}: wrong report title")
    body = html.unescape(re.sub(r"<[^>]+>", "", page))
    heading = re.search(r"Prev\. Trading Day of the Exchange[^\n]*Trading Day of the Exchange\s*\n([^\n]+)", body, re.I)
    fields = DATE_FIELD.findall(heading[1]) if heading else []
    if "(Final)" not in body or len(fields) != 2:
        raise ValueError(f"{product} {day}: missing final report or session dates")
    dd, mm, yy = fields[-1]
    if date(int(yy), MONTHS.index(mm) + 1, int(dd)) != day:
        raise ValueError(f"{product} {day}: wrong regular session date")
    if not re.search(r"END OF REPORT", body, re.I):
        raise ValueError(f"{product} {day}: truncated report")
    return body


def fetch_one(cache, product, day, pins, offline):
    name = filename(product, day)
    uri = REPORT_ROOT + name
    path = cache / name
    if pins is not None and name not in pins:
        raise ValueError(f"{name}: no reference digest")
    if path.is_file():
        raw = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Offline cache misses {name}")
    else:
        for attempt in range(4):
            try:
                req = Request(uri, headers={"User-Agent": "BetterBlack76-research/1.0"})
                with urlopen(req, timeout=30) as response:
                    raw = response.read()
                break
            except (URLError, TimeoutError, OSError) as exc:
                if attempt == 3 or (isinstance(exc, HTTPError) and exc.code == 404):
                    raise RuntimeError(f"Cannot download {uri}: {exc}") from exc
                time.sleep(2 ** attempt)
    digest = hashlib.sha256(raw).hexdigest()
    if pins is not None and pins[name] != digest:
        raise ValueError(f"{name}: expected {pins[name]}, got {digest}")
    report_body(raw, product, day)
    if not path.is_file():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as output:
            output.write(raw)
        os.replace(output.name, path)
    return name, digest


def sources(phase, cache, pins=None, offline=False, include_previous=False, *, sessions=None):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    dates = list(days_in(phase) if sessions is None else sessions)
    if include_previous:
        dates = [previous_session(dates[0]), *dates]
    jobs = [(product, d) for d in dates for product in TITLES]
    with ThreadPoolExecutor(4) as workers:
        results = workers.map(lambda job: fetch_one(cache, *job, pins, offline), jobs)
        return dict(results)


@dataclass(frozen=True)
class DayPrice:
    opening: int
    official: int
    volume: int


def number(token):
    return 0 if token in ("-", "--", "N/A") else int(token.replace(",", ""))


def parse_prices(raw, product, day):
    body = report_body(raw, product, day)
    options = product == "phso"
    prices = {}
    for line in body.splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        left, middle = parts[0].split(), parts[1].split()
        match = MATCH_MONTH.fullmatch(left[0]) if left else None
        if not match:
            continue
        month = f"20{match[2]}-{MONTHS.index(match[1]) + 1:02d}"
        if options:
            if len(left) != 8 or len(middle) != 7 or left[2] not in ("C", "P"):
                raise ValueError(f"{day}: invalid PHS detail: {line}")
            key = (month, number(left[1]), left[2])
            op, mark, volume = middle[0], middle[3], middle[6]
        else:
            if left[1:] == ["E", "X"] and middle == ["P", "I", "R", "E"] and parts[2].split()[:1] == ["D"]:
                continue  # HKEX prints EXPIRED across the three session columns.
            if len(left) != 6 or len(middle) != 6:
                raise ValueError(f"{day}: invalid HSI detail: {line}")
            key = month
            op, mark, volume = middle[0], middle[4], middle[3]
        if key in prices:
            raise ValueError(f"{day}: duplicate {key}")
        prices[key] = DayPrice(number(op), number(mark), number(volume))
    if not prices:
        raise ValueError(f"{day}: no {product} contracts")
    return prices


def bucket(month, strike):
    key = f"BB76-PHS-v1|{month}|{strike}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 5


@dataclass(frozen=True)
class Observation:
    day: date
    expiry: date
    strike: int
    side: str
    option: DayPrice
    future: DayPrice
    test: bool

    def key(self):
        return (self.day.isoformat(), self.expiry.isoformat(), self.strike, self.side)


def cohort(phase, cache, evaluation_bucket=None, *, sessions=None):
    if evaluation_bucket is None:
        evaluation_bucket = 1 if phase == "development" else 0
    rows, counts = [], Counter()
    for day in (days_in(phase) if sessions is None else sessions):
        counts["scheduled_sessions"] += 1
        options, futures = [parse_prices((cache / filename(p, day)).read_bytes(), p, day) for p in TITLES]
        slices = defaultdict(list)
        for (month, strike, side), option in sorted(options.items()):
            counts["listed_option_observations"] += 1
            expiry = EXPIRIES.get(month)
            if not expiry or not 5 <= (expiry - day).days <= 60:
                counts["outside_tenor"] += 1
                continue
            future = futures.get(month)
            if not future or min(future.opening, future.official, future.volume) <= 0:
                counts["no_eligible_future"] += 1
                continue
            if min(option.opening, option.official, option.volume) <= 0:
                counts["no_option_trade_or_mark"] += 1
                continue
            if abs(math.log(strike / future.opening)) > 0.12:
                counts["outside_moneyness"] += 1
                continue
            group = bucket(month, strike)
            if evaluation_bucket != 0 and group == 0:
                counts["untouched_bucket_0"] += 1
                continue
            slices[expiry].append(Observation(day, expiry, strike, side, option, future, group == evaluation_bucket))
        for group in slices.values():
            train = [q for q in group if not q.test]
            test = [q for q in group if q.test]
            if (len({q.strike for q in train}) < 8 or len({q.side for q in train}) < 2
                    or len({q.strike for q in test}) < 2):
                counts["excluded_sparse_slices"] += 1
                counts["excluded_sparse_observations"] += len(group)
                continue
            counts["used_slices"] += 1
            counts["calibration_observations"] += len(train)
            counts["scored_observations"] += len(test)
            rows.extend(group)
    if not rows:
        raise ValueError(f"{phase}: no qualifying slices")
    return rows, dict(sorted(counts.items()))
