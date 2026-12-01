"""PHS contract matching, calibration masking and parity with the frozen fitter."""
import csv
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import math
import subprocess
import tempfile
import unittest

from run import build_engine
from scripts.audit import black
from scripts.hkex_data import DayPrice, Observation, TITLES, bucket, fetch_one, filename, parse_prices
from scripts.hkex_phs import build_points, mixture, write_panel
from scripts.progress import Monitor

DAY = date(2026, 8, 3)
EXP = date(2026, 8, 21)


def report(product, rows):
    title = TITLES[product] + " DAILY MARKET REPORT"
    return (f"<TITLE>{title}</TITLE>\n<PRE>{title} (Final)\n"
            "Prev. Trading Day of the Exchange    Trading Day of the Exchange\n"
            "31 JUL 2026, FRIDAY      03 AUG 2026, MONDAY\n" + rows +
            "\n*** END OF REPORT ***</PRE>").encode()


class PHSChecks(unittest.TestCase):
    def test_regular_columns_and_product_guard(self):
        raw = report("phso", "AUG-26 20000 P 5 8 1 4 22 | 81 96 72 87 -10 17 19 | 0 0 0 0 0")
        self.assertEqual(parse_prices(raw, "phso", DAY)[("2026-08", 20000, "P")], DayPrice(81, 87, 19))
        with self.assertRaisesRegex(ValueError, "wrong report title"):
            parse_prices(raw.replace(b"FUTURES OPTIONS", b"OPTIONS"), "phso", DAY)
        with self.assertRaisesRegex(ValueError, "session date"):
            parse_prices(raw, "phso", date(2026, 8, 4))
        raw = report("hsif", "JUL-26 E X | P I R E | D 0 -123\n"
                     "AUG-26 100 110 90 99 8 | 20,114 20,900 19,900 150 20,240 +18 | 0 0 0 0 0")
        self.assertEqual(parse_prices(raw, "hsif", DAY), {"2026-08": DayPrice(20114, 20240, 150)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / filename("hsif", DAY)
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "expected"):
                fetch_one(path.parent, "hsif", DAY, {path.name: "wrong"}, offline=True)

    def test_both_reserved_sides_are_masked(self):
        q = Observation(DAY, EXP, 20000, "P", DayPrice(40, 52, 3), DayPrice(20001, 20111, 14), True)
        p = replace(q, side="C", option=DayPrice(500, 530, 420))
        t = replace(q, strike=20100, test=False)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for track in ("opening", "official"):
                write_panel(a, [t, q, p], track)
                write_panel(b, [t, replace(q, option=p.option), replace(p, option=q.option)], track)
                self.assertEqual(a.read_bytes(), b.read_bytes())
                with a.open() as stream:
                    rows = list(csv.DictReader(stream, delimiter="\t"))
                self.assertEqual([r["price"] for r in rows[1:]], ["NA", "NA"])
                self.assertEqual(rows[0]["price"], str(getattr(t.option, track)))
                self.assertEqual({r["forward"] for r in rows}, {str(getattr(t.future, track))})
        self.assertEqual(bucket("2026-08", 20000), int("796fe6e397a545bb", 16) % 5)

    def test_futures_martingale_and_flat_endpoint(self):
        for strength in (0, .5, 1):
            branches = mixture(20000., .05, .18, .12, .27, -.055, 8., strength)
            self.assertAlmostEqual(sum(w for w, f, sd in branches), 1, places=12)
            self.assertAlmostEqual(sum(w*f for w, f, sd in branches), 20000, places=8)
            if strength == 0:
                self.assertEqual(branches, [(1., 20000., .18 * math.sqrt(.05))])

    def test_point_fit_reproduces_original_native_calibration(self):
        args = SimpleNamespace(backend="cpu", arch=86, nvcc=None, threads=2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ui = Monitor(None, "quiet")
            try:
                original, points = build_engine(args, ui), build_points(args, ui)
            finally:
                ui.close(True, "built")
            panel, legacy = folder / "points.tsv", folder / "quoted.tsv"
            with panel.open("w") as point, legacy.open("w") as quote:
                point.write("day\texpiry\tside\tstrike\tprice\tforward\tdiscount\tyears\tsplit\n")
                quote.write("day\texpiry\tside\tstrike\tmid\tbid\task\tforward\tdiscount\tyears\tsplit\n")
                for k in range(86, 117, 2):
                    for side, sign in (("C", 1), ("P", -1)):
                        v = max(.01, black(100, k, (.19 - .0015 * (k-100)) * math.sqrt(.1), sign))
                        held = int(k % 10 == 0)
                        start = f"2026-08-03\t2026-08-21\t{side}\t{k}\t"
                        end = f"\t100\t1\t0.1\t{held}\n"
                        point.write(start + ("NA" if held else repr(v)) + end)
                        quote.write(start + f"{v}\t{v*.99}\t{v*1.01}" + end)
            a, b = folder / "a.csv", folder / "b.csv"
            subprocess.run([original, "fit", "--input", legacy, "--output", a, "--backend", "cpu",
                            "--threads", "2"], check=True, capture_output=True)
            subprocess.run([points, panel, b, "cpu", "2"], check=True, capture_output=True)
            with a.open() as stream, b.open() as check:
                quoted = [r for r in csv.DictReader(stream) if r["split"] == "1"]
                masked = list(csv.DictReader(check))
            self.assertEqual(len(quoted), len(masked))
            self.assertGreater(len(quoted), 0)
            for x, y in zip(quoted, masked):
                self.assertEqual((x["strike"], x["side"]), (y["strike"], y["side"]))
                for col in ("black", "model", "black_vol", "base_vol", "stress_vol", "jump", "hazard"):
                    self.assertAlmostEqual(float(x[col]), float(y[col]), places=10)
            panel.write_text(panel.read_text().replace("\tNA\t", "\t10.0\t", 1))
            denied = subprocess.run([points, panel, b, "cpu", "2"], capture_output=True)
            self.assertNotEqual(denied.returncode, 0)
            self.assertIn(b"must be masked", denied.stderr)


if __name__ == "__main__":
    unittest.main()
