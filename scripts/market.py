"""TAIFEX historical exports, calendar and deterministic strike holdout."""
import csv
import datetime as dt
import hashlib
import html
import io
import math
import os
import re
import socket
import statistics
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

WINDOWS = [("2024-11-04", "2024-11-29"), ("2025-04-01", "2025-04-30"),
           ("2026-11-02", "2026-11-27")]
ROOT = "https://www.taifex.com.tw/enl/"
PANEL_FIELDS = "day expiry side strike mid bid ask forward discount years split".split()

def dated(s):
    s = s.strip().replace("/", "-")
    return dt.date.fromisoformat(s if "-" in s else s[:4]+"-"+s[4:6]+"-"+s[6:8])

def sources(windows):
    out = {}
    for start, end in windows:
        a, b = dated(start), dated(end)
        if a > b:
            raise ValueError("La date de début dépasse la date de fin.")
        # Keep each HTTP response small and respect the exchange request window.
        while a <= b:
            z = min(b, a + dt.timedelta(days=13))
            for label, ep, code in [("options","optDataDown","TXO"),("futures","futDataDown","TX")]:
                q = urllib.parse.urlencode(dict(down_type=1, commodity_id=code,
                    queryStartDate=a.strftime("%Y/%m/%d"), queryEndDate=z.strftime("%Y/%m/%d")))
                out[f"{label}_{a}_{z}.csv"] = ROOT+"eng3/"+ep+"?"+q
            a = z + dt.timedelta(days=1)
        # Prior to December 2025 the CSV omits the contract date.
        if dated(start) < dt.date(2025,12,8):
            a, z = dated(start), b + dt.timedelta(days=78)
            q = urllib.parse.urlencode(dict(commodityIds=2, start_year=a.year,
                start_month=f"{a.month:02d}", end_year=z.year, end_month=f"{z.month:02d}"))
            out[f"calendar_{start}_{end}.html"] = ROOT+"eng5/optIndxFSP?"+q
    return out

def download(cache, windows, ui, pinned=None, offline=False):
    cache.mkdir(parents=True, exist_ok=True)
    urls = sources(windows)
    manifest = {}
    for i,(name,url) in enumerate(urls.items()):
        path = cache/name
        ui.update("Acquisition TAIFEX",i,len(urls),"fichiers",name,True)
        def check(data):
            head = data[:1000].lower()
            if name.endswith(".csv") and not (b"trading session" in head and b"contract" in head):
                raise ValueError("Le serveur n'a pas livré un CSV de cotations.")
            if name.endswith(".html") and not re.search(rb"20\d\d/\d\d/\d\d\s*</td>",data,re.I):
                raise ValueError("Le serveur n'a pas livré le calendrier des règlements.")
            raw_digest = hashlib.sha256(data).hexdigest()
            if name.endswith(".html"):
                calendar = parse_calendar(data.decode("utf-8",errors="replace"))
                if not calendar: raise ValueError("Table des échéances vide.")
                # Navigation and session-specific HTML may change without affecting dates.
                dates = "".join(f"{k},{v}\n" for k,v in sorted(calendar.items())).encode("ascii")
                digest = hashlib.sha256(dates).hexdigest()
            else: digest = raw_digest
            if pinned and name in pinned and pinned[name]["sha256"] != digest:
                raise ValueError(f"SHA-256 différent de la référence pour {name}.")
            return {"sha256":digest,"raw_sha256":raw_digest,"hash_scope":"series_dates" if name.endswith(".html") else "raw_csv","bytes":len(data),"url":url}
        if path.exists():
            try:
                manifest[name] = check(path.read_bytes())
                continue
            except ValueError:
                if offline: raise
        if offline:
            raise FileNotFoundError(f"Cache incomplet en mode hors ligne : {path}")
        for attempt in range(1,4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent":"Better-Black-76/1.0 (TAIFEX historical CSV)"})
                chunks, size = [], 0
                with urllib.request.urlopen(request,timeout=55) as resp:
                    total = int(resp.headers.get("Content-Length") or 0)
                    while True:
                        block = resp.read(128*1024)
                        if not block: break
                        chunks.append(block)
                        size += len(block)
                        suffix = f" / {total/1e6:.1f} Mo ({100*size/total:.0f} %)" if total else ""
                        ui.update("Acquisition TAIFEX",i,len(urls),"fichiers",
                                  f"{name} | {size/1e6:.1f} Mo{suffix}")
                data = b"".join(chunks)
                manifest[name] = check(data)
                temp = path.with_suffix(path.suffix+f".{os.getpid()}.part")
                temp.write_bytes(data)
                os.replace(temp,path)
                break
            except (OSError, ValueError, socket.timeout) as exc:
                if attempt == 3: raise RuntimeError(f"{name} : {exc}") from exc
                ui.update("Acquisition TAIFEX",i,len(urls),"fichiers",f"{name} | reprise {attempt+1}/3",True)
                time.sleep(attempt)
    ui.update("Acquisition TAIFEX",len(urls),len(urls),"fichiers","octets vérifiés",True)
    return manifest

def parse_calendar(raw):
    dates = {}
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>",raw,re.I|re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>","",c)).strip() for c in
                 re.findall(r"<td\b[^>]*>(.*?)</td>",row,re.I|re.S)]
        for i in range(len(cells)-2):
            if re.fullmatch(r"\d{4}/\d{2}/\d{2}",cells[i]) and re.fullmatch(r"\d{6}(?:[WF]\d)?",cells[i+1]):
                if re.fullmatch(r"[\d,.]+",cells[i+2]): dates[cells[i+1]] = dated(cells[i])
    return dates

def calendar_dates(files):
    dates = {}
    for path in files:
        if path.suffix==".csv":
            with path.open(newline="",encoding="utf-8") as fh:
                for r in csv.DictReader(fh): dates[r["series"]]=dated(r["expiry"])
        else: dates.update(parse_calendar(path.read_text(encoding="utf-8",errors="replace")))
    return dates

def is_test(expiry,strike):
    key = f"BB76-v1|{expiry}|{strike}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:4],"big") % 4 == 0

def number(s):
    try:
        x = float(s.strip().replace(",",""))
        return x if math.isfinite(x) else None
    except (ValueError,AttributeError): return None

def inside_quote(b,a):
    return b is not None and a is not None and 0 < b <= a and (a-b) <= 0.40*(a+b)/2

def rows(path):
    raw = path.read_bytes()
    try: txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError: txt = raw.decode("cp950",errors="replace")
    reader = csv.reader(io.StringIO(txt))
    headers = [s.lower().strip().replace("_"," ") for s in next(reader)]
    keys = {k:i for i,k in enumerate(headers) if k}
    for values in reader:
        if values and any(v.strip() for v in values):
            yield {k:values[i].strip() if i < len(values) else "" for k,i in keys.items()}

def prepare(cache, manifest, run, rate, ui):
    paths = [cache/n for n in manifest]
    calendars = calendar_dates(p for p in paths if p.name.startswith("calendar_"))
    books, futures, sessions = defaultdict(dict), {}, set()
    counts = Counter()
    paths = sorted((p for p in paths if p.name.startswith(("options_","futures_"))), key=lambda p: (not p.name.startswith("options_"),p.name))
    listed_dates = {}
    for i,path in enumerate(paths):
        ui.update("Lecture des cotations",i,len(paths),"fichiers",path.name,True)
        kind, start, end = path.stem.split("_")
        for r in rows(path):
            day = dated(r["date"])
            if not (dated(start) <= day <= dated(end)): raise ValueError(f"Date inattendue dans {path.name} : {day}")
            if r["contract"] != ("TXO" if kind=="options" else "TX") or r["trading session"].lower()!="regular": continue
            counts[kind+"_regular"] += 1
            if kind=="options": sessions.add(day)
            series = r["contract month(week)"]
            if "/" in series: continue
            expiry = calendars.get(series)
            if kind=="options" and r.get("contract date","").isdigit():
                listed_dates[day,series] = dated(r["contract date"])
            if not expiry: expiry = listed_dates.get((day,series))
            if expiry is None or not 1 <= (expiry-day).days <= 75: continue
            bid,ask = number(r["best bid"]),number(r["best ask"])
            if not inside_quote(bid,ask): continue
            if kind=="futures":
                if re.fullmatch(r"\d{6}",series): futures[day,expiry] = (bid+ask)*0.5
                continue
            strike = number(r["strike price"])
            if strike is None or strike <= 0 or not strike.is_integer(): raise ValueError("Strike TXO invalide.")
            side = {"Call":"C","Put":"P"}[r["call/put"]]
            key = (int(strike),side)
            if key in books[day,expiry] and books[day,expiry][key] != (bid,ask):
                raise ValueError(f"Cotation TXO en double : {day} {expiry} {key}")
            books[day,expiry][key] = bid,ask
    ui.update("Lecture des cotations",len(paths),len(paths),"fichiers","séance régulière",True)
    groups = sorted(books)
    with (run/"panel.tsv").open("w",newline="",encoding="utf-8") as fh:
        writer = csv.writer(fh,delimiter="\t",lineterminator="\n")
        writer.writerow(PANEL_FIELDS)
        for i,(day,expiry) in enumerate(groups):
            ui.update("Parité et séparation des strikes",i,len(groups),"coupes",str(day))
            quotes = books[day,expiry]
            t=(expiry-day).days/365
            disc=math.exp(-rate*t)
            strikes=sorted({k for k,_ in quotes})
            pairs = []
            for k in strikes:
                if is_test(expiry,k) or (k,"C") not in quotes or (k,"P") not in quotes: continue
                cb,ca = quotes[k,"C"]
                pb,pa = quotes[k,"P"]
                pairs.append(((ca-cb)+(pa-pb),k,k+(ca+cb-pa-pb)/(2*disc)))
            if len(pairs)<5:
                counts["insufficient_parity_pairs"]+=1
                continue
            f = statistics.median(p[2] for p in sorted(pairs)[:9])
            if f <= 0: continue
            group=[]
            for k in strikes:
                side="P" if k<f else "C"
                if abs(math.log(k/f))>0.15 or (k,side) not in quotes: continue
                b,a=quotes[k,side]
                group.append((day,expiry,side,k,(a+b)/2,b,a,f,disc,t,int(is_test(expiry,k))))
            train=[x for x in group if not x[-1]]
            if len(train)<12 or min(sum(x[2]==s for x in train) for s in "CP")<3:
                counts["insufficient_training"]+=1
                continue
            writer.writerows(group)
            counts["slices"]+=1
            counts["training"]+=len(train)
            counts["test"]+=len(group)-len(train)
    ui.update("Parité et séparation des strikes",len(groups),len(groups),"coupes",f"{counts['slices']} retenues",True)
    counts["dates"]=len(sessions)
    if not counts["test"]: raise ValueError("Aucune cotation de test admissible pour cette période.")
    return books,futures,sorted(sessions),dict(counts)
