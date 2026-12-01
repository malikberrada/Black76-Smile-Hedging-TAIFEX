"""Market-input causality, bounds and common-strike parity of the opening curve."""
from dataclasses import replace
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.audit import black
from scripts.hkex_data import DayPrice, Observation, bucket, filename, previous_session
from scripts.hkex_opening_data import grouping, prior_panel
from scripts.hkex_opening_model import Policy, Surface

DAY, EXP = date(2026, 7, 2), date(2026, 7, 17)
THETA = (.19, .14, .29, -.035, 6.0)
POLICY = Policy(.25, .5, 1., .5)


def data():
    f = DayPrice(20000, 20140, 100)
    out = []
    for k in range(18400, 21601, 200):
        for s in ("C", "P"):
            v = int(black(20112, k, .055, 1 if s == "C" else -1)) + 5
            out.append(Observation(DAY, EXP, k, s, DayPrice(v, v+33, 3), f, k % 400 == 0))
    return out


class OpeningChecks(unittest.TestCase):
    def test_no_reserved_prices_or_current_close(self):
        rows = data()
        alt = [replace(q, option=DayPrice(q.option.opening * (40 if q.test else 1), 99999, 800),
                       future=DayPrice(q.future.opening, 50000, 10000)) for q in rows]
        np.testing.assert_array_equal(Surface(rows, THETA, THETA).predict(POLICY),
                                      Surface(alt, THETA, THETA).predict(POLICY))

    def test_one_curve_for_calls_and_puts(self):
        rows = data()
        model = Surface(rows, THETA, (.21, .13, .32, -.025, 5.))
        cube = model.components(POLICY)
        a, b = model.fit_shifts(cube, POLICY.shift_fraction, POLICY.volatility_fraction)
        self.assertLessEqual(abs(a), 2)
        self.assertLessEqual(abs(b), 2)
        effective_f = 20000 * (1 + .005*a)
        values = model.predict(POLICY, cube)
        ks = np.array([q.strike for q in rows if q.test and q.side == "C"])
        calls, puts = values[::2], values[1::2]
        np.testing.assert_allclose(calls - puts, effective_f - ks, rtol=0, atol=1.e-8)
        self.assertTrue(np.all(np.diff(calls) <= 0) and np.all(np.diff(puts) >= 0))
        self.assertTrue(np.all(np.diff(calls, 2) >= 0) and np.all(np.diff(puts, 2) >= 0))
        self.assertTrue(np.all(calls >= 0) and np.all(puts >= 0))
        flat = model.predict(Policy(0, 0, 0, 0))
        np.testing.assert_allclose(flat, [black(20000, q.strike, THETA[0] * ((EXP-DAY).days/365)**.5,
                                               1 if q.side == "C" else -1) for q in rows if q.test],
                                   rtol=1.e-11, atol=1.e-10)
        same_input = model.predict(Policy(.25, .5, 0., .5))
        np.testing.assert_allclose(same_input[::2]-same_input[1::2], 20000-ks, rtol=0, atol=1.e-8)

    def test_previous_close_masked_for_entire_contract_month(self):
        month = EXP.isoformat()[:7]
        past = previous_session(DAY)
        self.assertEqual(past, date(2026, 6, 30))
        f = DayPrice(20000, 20000, 0)
        marks = {(month, k, s): DayPrice(0, 185, 0) for k in range(18600, 21501, 50) for s in ("C", "P")}
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            for p in ("phso", "hsif"):
                (cache / filename(p, past)).write_bytes(b"synthetic")
            for fold in (0, 1, 2, 3, 4):
                q = next(replace(q, test=True) for q in data() if bucket(month, q.strike) == fold)
                with patch("scripts.hkex_opening_data.parse_prices", side_effect=[marks, {month:f}]):
                    lagged = prior_panel(grouping([q]), cache, fold)
                self.assertEqual(sum(r.test for r in lagged), 1)
                self.assertEqual({r.day for r in lagged}, {past})
                allowed = {1, 2, 3, 4} - {fold}
                for r in lagged:
                    if not r.test:
                        self.assertIn(bucket(month,r.strike), allowed)
                        self.assertEqual(r.option.official, 185)


if __name__ == "__main__":
    unittest.main()
