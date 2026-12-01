"""Regression checks for causal training and paired counts in the TX accuracy study."""
import unittest

import numpy as np
from scripts import tx_direction_accuracy as model


class AccuracyDirectionTests(unittest.TestCase):
    def test_threshold_uses_the_training_majority_symmetrically(self):
        scores = np.arange(101)
        self.assertEqual(model.cut_at_fraction(scores, .6, .2), 20.0)
        self.assertEqual(model.cut_at_fraction(scores, .4, .2), 80.0)

    def test_outcome_must_have_arrived_before_validation(self):
        rows = [{"date": "2014-03-20", "next_date": "2014-03-21"},
                {"date": "2014-03-31", "next_date": "2014-04-01"},
                {"date": "2014-04-01", "next_date": "2014-04-02"},
                {"date": "2014-06-30", "next_date": "2014-07-01"}]
        prefix, held = model.validation_splits(rows, [("2014-04-01", "2014-06-30")])[0]
        self.assertEqual(prefix, rows[:1])
        self.assertEqual(held, rows[2:3])

    def test_fixed_cutoff_does_not_depend_on_later_origins_or_outcomes(self):
        base = dict(features=["r"], weights=[1.0], intercept=0.0, prior=.55)
        profile = dict(training_end="2014-12-31", v3_direction=dict(base, cutoff=-.3),
                       black_calibrated=base, black_accuracy=dict(base, cutoff=.1))
        rows = [dict(date="2015-01-02", previous_move=1, ranks={"r": -.2}),
                dict(date="2015-01-05", previous_move=-1, ranks={"r": -3.0})]
        one, _ = model.forecast(rows[:1], profile)
        both, _ = model.forecast(rows, profile)
        self.assertEqual({k: bool(v[0]) for k, v in one.items()}, {k: bool(v[0]) for k, v in both.items()})
        self.assertTrue(one["v3_direction"][0])
        self.assertFalse(one["black_calibrated"][0])
        self.assertFalse(both["v3_direction"][1])

    def test_paired_count_is_correct_calls_won_minus_calls_lost(self):
        ledger = []
        for i, (up, v3, black) in enumerate(((1, "up", "down"), (0, "down", "up"), (0, "up", "down"))):
            ledger.append(dict(date=f"2015-01-0{i + 2}", up=up, v3_direction_call=v3, black_calibrated_call=black,
                               black_accuracy_call=black, always_up_call="up", persistence_call="up"))
        result = model.statistics(ledger)
        pair = result["paired"]["black_calibrated"]
        self.assertEqual((pair["v3_only_correct"], pair["control_only_correct"], pair["net_correct"]), (2, 1, 1))
        self.assertEqual(result["metrics"]["v3_direction"]["down_correct"], 1)


if __name__ == "__main__":
    unittest.main()
