import math
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import tx_direction_data as data, tx_direction_markets as markets
from scripts import tx_direction_optimized as model, tx_direction_two_sided as both


class TwoSidedTests(unittest.TestCase):
    def test_selection_rewards_correct_forecasts_on_both_sides(self):
        self.assertEqual(both.objective(100, 0, 100, 80), 0)
        self.assertEqual(both.objective(0, 80, 100, 80), 0)
        self.assertAlmostEqual(both.objective(60, 48, 100, 80), .6)
        self.assertLess(both.objective(90, 8, 100, 80), both.objective(55, 44, 100, 80))
        with self.assertRaises(ValueError):
            both.objective(5, 0, 5, 0)

    def test_cash_changes_follow_the_same_contract_and_consecutive_marks(self):
        previous = (100., 98., "201201")
        moves = both.cash_moves(previous, 102., 99., "201201", .01)
        self.assertAlmostEqual(moves["cash_return"], math.log(1.02)/.01)
        self.assertAlmostEqual(moves["basis_change"], (math.log(1.02)-math.log(99/98))/.01)
        rolled = both.cash_moves(previous, 102., 103., "201202", .01)
        self.assertEqual(rolled["cash_return"], moves["cash_return"])
        self.assertIsNone(rolled["basis_change"])
        for earlier, cash in ((None, 102.), (previous, None)):
            self.assertEqual(both.cash_moves(earlier, cash, 99., "201201", .01),
                             {"cash_return": None, "basis_change": None})

    def test_fitted_rule_and_as_of_boundary(self):
        rows = []
        for i in range(44):
            d = date(2008, 1, 1) + timedelta(days=i)
            rows.append(dict(date=d.isoformat(), next_date=(d+timedelta(days=1)).isoformat(),
                             ranks={"x": 1. if i % 2 else -1.}, up=i % 2))
        fitted, selected = both.select(rows, [("2008-01-21", "2008-02-01")], [("x",)])
        self.assertEqual(selected["harmonic_recall"], 1)
        profile = {"training_end": "2008-02-14", "objective": "two_sided", **dict.fromkeys(model.RULES, fitted)}
        with self.assertRaises(ValueError):
            model.forecast([{"date": "2008-02-14", "ranks": {"x": 1.}}], profile)
        blank = [{"date": "2008-02-15", "ranks": {"x": -1.}}, {"date": "2008-02-18", "ranks": {"x": 1.}}]
        self.assertEqual(model.forecast(blank, profile)["v3_direction"].tolist(), [False, True])
        self.assertEqual(both.cutoff(np.array([0., 1.]), .5), .5)
        with self.assertRaises(ValueError):
            both.fit("toy", ("2008-01-01", "2008-01-10", "2008-02-01", "2008-02-20", ()), rows, {}, {})

    def test_confirmation_preserves_up_calls_and_retains_bearish_boundary_ties(self):
        fitted = dict(features=["x"], weights=[1.], intercept=0., cutoff=0.)
        second = dict(fitted, features=["signal"])
        base = dict(training_end="2008-01-01", **dict.fromkeys(model.RULES, fitted))
        direction = dict(objective="two_sided", era="toy", training_start="2007-01-01", training_end="2008-01-01",
                         test_start="2008-01-02", test_end="2008-12-31", **dict.fromkeys(model.RULES, second))
        def row(a, b, y):
            return dict(date="2007-09-01", next_date="2007-09-03", ranks=dict(x=a, signal=b), up=y)
        rows = [row(-1, j, 0) for j in (1, 2, 3, 4, 4, 5)] + [row(-1, 6, 1), row(1, -9, 1)]
        profile = both.confirm_profile(base, direction, rows, {}, {})
        rule = profile["rules"]["v3_direction"]
        self.assertEqual((rule["required_downs"], rule["cutoff"], rule["retained_downs"]), (4, 4., 5))
        fresh = [dict(date="2008-01-03", ranks=r["ranks"]) for r in rows]
        call = model.forecast(fresh, profile)["v3_direction"].tolist()
        self.assertEqual(call, [False]*5 + [True, True, True])
        profile = both.confirm_profile(base, direction, [row(1, 3, 0), row(-1, 4, 1)], {}, {})
        self.assertIsNone(profile["rules"]["v3_direction"]["cutoff"])
        self.assertFalse(model.forecast([fresh[0]], profile)["v3_direction"][0])

    def test_cash_rank_prediction_does_not_read_labels_or_future_quotes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            days = [date(2012, 1, 2) + timedelta(days=i) for i in range(18)]
            features, signals = [], []
            for i, d in enumerate(days):
                key = dict(date=d.isoformat(), contract=data.contract_at_close(d))
                features.append(dict(**key, close=100+i, vol_source="option_slice", previous_move=1,
                                     black_up=.49, smile_up=.50, **dict.fromkeys(data.FIELDS, .1)))
                signals.append(dict(**key, cash_close=100+i/2, volume_imbalance=.1, wing_imbalance=.2))
            def write(fs, ms):
                data.dump_csv(path/"features.csv", data.ASOF_COLUMNS, fs)
                data.dump_csv(path/"market_signals.csv", markets.SIGNALS, ms)
            fitted = {"features": ["cash_return", "basis_change"], "weights": [1., -.5], "intercept": 0., "cutoff": 0.}
            profile = dict(training_end="2011-12-31", objective="two_sided", **dict.fromkeys(model.RULES, fitted))
            write(features[:-1], signals[:-1])
            origin = days[-2].isoformat()
            before = model.predict(path, path, origin, profile)
            write(features, signals[:-1] + [dict(signals[-1], cash_close=-2)])
            (path/"outcomes.csv").write_text("invalid future label")
            self.assertEqual(before, model.predict(path, path, origin, profile))


if __name__ == "__main__":
    unittest.main()
