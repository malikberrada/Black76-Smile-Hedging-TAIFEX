"""Fetch or repair the public HKEX reports and verify their original SHA-256 pins."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zlib


PIN_SET = "0347df8d75cf2f5e6f1caafbca82b56a2cef60fa331c4c6f2d5d296214e83d5c"
ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    "hkex_opening/develop_sources.json",
    "hkex_opening/confirm_sources.json",
    "hkex_phs/development_sources.json",
    "hkex_opening/repeat_sources.json",
    "hkex_phs/validation_sources.json",
)
DIRECT = "https://www.hkex.com.hk/eng/stat/dmstat/dayrpt/"
MIRROR = "https://sc.hkex.com.hk/TuniS/www.hkex.com.hk/eng/stat/dmstat/dayrpt/"
FIRST = "phso251231.htm"
MAX_BYTES = 8 * 1024 * 1024
HTML_TITLE = re.compile(br"<title\b[^>]*>([^<]{0,200})</title>", re.I)
PRE = re.compile(br"<pre\b[^>]*>(.*?)</pre\s*>", re.I | re.S)
LOCALE = b'<meta name="MS.LOCALE" content="EN-US">'
CONTENT_TYPE = b'<meta http-equiv="Content-Type" content="text/html; charset=iso-8859-1">'
HEADERS = {
    "phso": b"<HTML><HEAD>\r\n" + LOCALE
    + b"\r\n<TITLE>HANG SENG INDEX FUTURES OPTIONS DAILY MARKET REPORT</TITLE>\r\n"
    + CONTENT_TYPE + b"\r\n</HEAD><BODY><PRE>",
    "hsif": b"<HTML><HEAD>" + LOCALE
    + b"<TITLE>HANG SENG INDEX FUTURES DAILY MARKET REPORT</TITLE>\r\n"
    + CONTENT_TYPE + b"\r\n</HEAD>\r\n<BODY><PRE>",
}
FOOTER = b"</PRE></BODY></HTML>\r\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_pins():
    pins = {}
    for name in MANIFESTS:
        path = ROOT / "reference" / name
        ref = json.loads(path.read_text(encoding="utf-8"))
        for report, digest in ref["sha256"].items():
            if report in pins and pins[report] != digest:
                raise ValueError(f"Empreintes contradictoires pour {report}.")
            pins[report] = digest
    entries = "".join(f"{name} {digest}\n" for name, digest in sorted(pins.items()))
    if sha(entries.encode("ascii")) != PIN_SET:
        raise ValueError("Les manifestes HKEX de ce projet diffèrent de la révision V3/SVI attendue.")
    return pins


def exact_copy(raw, name, expected):
    """Return a candidate only if its full byte stream matches the original pin."""
    if sha(raw) == expected:
        return raw, "identique"
    if raw.startswith(b"\x1f\x8b"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                raw = stream.read(MAX_BYTES + 1)
        except (OSError, EOFError, zlib.error):
            return None
        if len(raw) > MAX_BYTES:
            return None
        if sha(raw) == expected:
            return raw, "décompression"
    body = PRE.search(raw)
    if body:
        # Both HKEX addresses serve the English table. The mirror can rewrite
        # the HTML character-set declaration. Retain the complete PRE payload.
        content = body[1].replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        lf = HEADERS[name[:4]].replace(b"\r\n", b"\n") + content + FOOTER.replace(b"\r\n", b"\n")
        # Both newline conventions occur in the original reference corpus.
        for copy in (lf, lf.replace(b"\n", b"\r\n")):
            if sha(copy) == expected:
                return copy, "habillage HTML restauré"
    return None


def install(path, raw):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def observation(data, source):
    title = HTML_TITLE.search(data[:16384])
    return {
        "source": source,
        "octets_lus": len(data),
        "sha256": sha(data),
        "titre_html": title[1].decode("latin-1", "replace") if title else None,
    }


class Unavailable(Exception):
    def __init__(self, name, expected, attempts):
        self.details = {"rapport": name, "sha256_attendu": expected, "essais": attempts}
        super().__init__(f"Aucune copie conforme de {name}.")


def read_remote(url):
    headers = {"User-Agent": "BetterBlack76-research/1.0", "Accept-Encoding": "identity"}
    with urlopen(Request(url, headers=headers), timeout=25) as response:
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Réponse HKEX trop volumineuse.")
        info = {"statut_http": response.status, "type": response.headers.get("Content-Type")}
        return data, info


def repair(cache, name, expected):
    path = cache / name
    attempts = []
    if path.is_file():
        raw = path.read_bytes()
        candidate = exact_copy(raw, name, expected)
        if candidate:
            copy, method = candidate
            if method == "identique":
                return "déjà conforme"
            install(path, copy)
            return f"cache local ({method})"
        attempts.append(observation(raw, "cache local"))
    for url in (DIRECT + name, MIRROR + name, DIRECT + name + "?sc_lang=en"):
        try:
            raw, info = read_remote(url)
        except HTTPError as exc:
            attempts.append({"source": url, "statut_http": exc.code, "erreur": str(exc.reason)})
            continue
        except (URLError, OSError, HTTPException, ValueError) as exc:
            attempts.append({"source": url, "erreur": str(exc)})
            continue
        candidate = exact_copy(raw, name, expected)
        if candidate:
            copy, method = candidate
            install(path, copy)
            server = "miroir HKEX" if url.startswith(MIRROR) else "HKEX"
            return f"{server} ({method})"
        attempts.append({**observation(raw, url), **info})
    raise Unavailable(name, expected, attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache/hkex-phs")
    parser.add_argument("--report", help="Verify one named report (default: all 452)")
    args = parser.parse_args()
    try:
        pins = load_pins()
        if args.report is not None and args.report not in pins:
            parser.error("Nom de rapport absent des manifestes.")
        names = [args.report] if args.report else [FIRST] + sorted(pins.keys() - {FIRST})
        args.cache.mkdir(parents=True, exist_ok=True)
        first = names[0]
        counts = Counter()
        method = repair(args.cache, first, pins[first])
        counts[method] += 1
        print(f"[1/{len(names)}] {first} | {method} | SHA-256 {pins[first]}", flush=True)
        # Batches limit unnecessary requests if an exchange endpoint fails.
        with ThreadPoolExecutor(max_workers=4) as workers:
            for start in range(1, len(names), 20):
                batch = names[start:start + 20]
                results = workers.map(repair, [args.cache] * len(batch), batch, [pins[n] for n in batch])
                counts.update(results)
                print(f"[{start+len(batch)}/{len(names)}] rapports conformes", flush=True)
        print(f"{len(names)}/{len(names)} rapports conformes. Cache : {args.cache.resolve()}")
        for method, count in sorted(counts.items()):
            print(f"  {count} | {method}")
        return 0
    except Unavailable as exc:
        path = ROOT / "runs/hkex_repair/diagnostic.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        install(path, (json.dumps(exc.details, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        print(f"{exc} Diagnostic : {path.resolve()}", file=sys.stderr)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Depuis la racine de smile_study, vérifier les chemins et les manifestes. {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
