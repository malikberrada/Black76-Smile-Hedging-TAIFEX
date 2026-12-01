"""Regression checks for the direction, roll, data timing, and historical split."""
import math
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import tx_direction as model, tx_direction_data as data


class TXDirectionTests(unittest.TestCase):
    def test_risk_neutral_digital(self):
        for vol in (0.08, 0.2, 0.85):
            black, smile = data.option_probabilities((vol, vol, vol, 0, 3.0, 120.0))
            self.assertLess(black, 0.5)
            self.assertAlmostEqual(smile, black, places=13)
        flat, base, stress, jump, hazard = 0.24, 0.17, 0.47, -0.09, 7.0
        _, actual = data.option_probabilities((flat, base, stress, jump, hazard, 100.0))
        h = data.HORIZON
        norm = lambda z: 0.5 * math.erfc(-z / math.sqrt(2))
        sd = base * math.sqrt(h)
        atom = math.exp(-hazard*h)*norm((-hazard*jump*h-sd*sd/2)/sd)
        increments = []
        for i in range(10000):
            s = h * ((i+0.5)/10000)
            v = base**2*s + stress**2*(h-s)
            increments.append(math.exp(-hazard*s)*hazard*h/10000 *
                              norm((math.log1p(jump)-hazard*jump*s-0.5*v)/math.sqrt(v)))
        self.assertAlmostEqual(actual, atom+math.fsum(increments), places=9)

    def test_same_contract_over_roll(self):
        start, end = date(2024, 12, 10), date(2024, 12, 11)
        self.assertEqual(data.contract_at_close(start), "202412")
        self.assertEqual(data.contract_at_close(end), "202501")
        bars = {(end, "202501"): (120,125,119,121), (end, "202412"): (99,100,97,98)}
        row = {"date": start.isoformat(), "contract": "202412", "close": "100"}
        self.assertEqual(data.outcome(row,end,bars)["direction"], "down")
        del bars[end,"202412"]
        self.assertEqual(data.outcome(row,end,bars)["direction"], "missing")
        bars[end,"202412"] = (100,103,99,100)
        self.assertEqual(data.outcome(row,end,bars)["direction"], "flat")
        self.assertEqual(data.outcome(row,None,bars)["direction"], "pending")

    def test_future_marks_cannot_change_an_issued_vector(self):
        prev, day, future = date(2024, 5, 7), date(2024, 5, 8), date(2024, 5, 9)
        bars = {(prev,"202405"):(98,102,97,100), (day,"202405"):(103,108,102,106)}
        params = (.25,.18,.4,-.03,6,105)
        original = data.dated_features(day,[prev],bars,params)
        bars[future,"202405"] = (100,500,10,500)
        self.assertEqual(original,data.dated_features(day,[prev],bars,params))
        self.assertEqual(original["vol_source"],"option_slice")
        fallback = data.dated_features(day,[prev],bars,None)
        self.assertEqual(fallback["black_up"],fallback["smile_up"])

    def test_realization_after_cutoff_is_excluded(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            row = dict(date="2024-10-31",contract="202411",close=100)
            data.dump_csv(folder/"features.csv",tuple(row),[row])
            data.dump_csv(folder/"outcomes.csv",data.OUTCOME_COLUMNS,[
                dict(date=row["date"],contract=row["contract"],next_date="2024-11-01",next_close=110,direction="up")])
            rows, counts = model.labeled(folder, model.TRAIN_START, model.TRAIN_END)
            self.assertFalse(rows)
            self.assertEqual(counts,{"pending_or_beyond_end":1})

    def test_calibration_and_training_boundary(self):
        rows = [{"f":v, "up":int(v>0)} for v in (-2,-1,1,2)]
        fitted = model.fit_logit(rows,("f",),0.1)
        p = model.probabilities(rows,fitted)
        np.testing.assert_array_equal(p>=0.5, [False,False,True,True])
        with self.assertRaisesRegex(ValueError,"overlaps"):
            model.forecast_all([{"date":model.TRAIN_END}],{"training_end":model.TRAIN_END})
        with self.assertRaisesRegex(ValueError,"outside"):
            model.training_profile([{"date":model.TRAIN_END,"next_date":model.TEST_START}])
        ci = model.paired_intervals(np.array([0,1,0,1]), {"v3_direction":np.array([False,True,False,True]),
                                  "identical":np.array([False,True,False,True])})
        self.assertEqual(ci["identical"]["ci95"],[0.0,0.0])


if __name__ == "__main__":
    unittest.main()
