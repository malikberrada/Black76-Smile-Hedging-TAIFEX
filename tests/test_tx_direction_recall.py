"""Regression checks for recovery of missed rises and genuinely later inference."""
from copy import deepcopy
import unittest

import numpy as np
from scripts import tx_direction_optimized as optimized, tx_direction_recall as recall


def row(score, vol, up):
    ranks = dict.fromkeys(recall.AXES, 0.0)
    ranks.update(signal=score, log_vol=vol)
    return {"ranks": ranks, "up": up}


class RiseRecallTests(unittest.TestCase):
    def setUp(self):
        self.model = {"features": ["signal"], "weights": [1.0], "intercept": 0.0, "cutoff": 0.0}
        self.train = ([row(-9., -1, 1)] * 24 + [row(-10., -1, 0)] * 3 +
                      [row(-1., 1, 1)] * 24 + [row(-2., 1, 0)] * 7 + [row(1., 1, 1)])

    def test_selects_strict_cutoff_in_each_supported_state(self):
        gate = recall.fit_rule(self.train, self.model)
        self.assertEqual((gate["axes"], gate["cutoffs"]), (["log_vol"], [-9., -1.]))
        self.assertEqual(gate["calibration_down_correct"], 10)
        calls = recall.rule_calls(self.train, self.model, gate)
        self.assertEqual(int((~calls["pooled"]).sum()), 3)
        self.assertTrue(all(new for r, new in zip(self.train, calls["selected"]) if r["up"]))
        self.assertFalse((calls["base"] & ~calls["selected"]).any())

    def test_sparse_state_uses_pooled_minimum_and_ties_go_up(self):
        train = [row(-9., -1, 1)] * 20 + [row(-1., 1, 1)] * 19 + [row(-2., 1, 0)] * 8
        gate = recall.fit_rule(train, self.model)
        self.assertEqual(gate["axes"], [])
        calls = recall.rule_calls([row(-9.+1.e-14, 1, 0), row(-9.-1.e-14, -1, 0),
                                   row(-9.001, 1, 0)], self.model, gate)
        self.assertEqual(calls["selected"].tolist(), [True, True, False])

    def test_inference_rejects_calibration_dates_and_ignores_future_labels(self):
        gate = recall.fit_rule(self.train, self.model)
        profile = {"training_end": "2008-12-31", "rise_recall": {
            "end": "2011-12-31", "rules": dict.fromkeys(recall.RULES, gate)}, **dict.fromkeys(recall.RULES, self.model)}
        past = {**row(-2., 1, 0), "date": "2011-12-31"}
        with self.assertRaises(ValueError):
            optimized.forecast([past], profile)
        current = {**row(-2., 1, 0), "date": "2012-01-03"}
        following = {**row(100., -1, 1), "date": "2012-01-04"}
        actual = optimized.forecast([current], profile)
        changed = deepcopy(current)
        changed.pop("up")
        later = optimized.forecast([changed, following], profile)
        self.assertTrue(all(actual[k][0] == later[k][0] for k in actual))
        self.assertFalse(actual["v3_direction"][0])
        self.assertTrue(optimized.forecast([changed], profile, pooled=True)["v3_direction"][0])

    def test_counts_balance_gains_and_losses(self):
        y = np.array([True, True, False, False, False])
        base = np.array([True, False, False, False, True])
        after = np.array([True, True, True, False, True])
        outcome = recall.directional_counts(y, base, after)
        self.assertEqual((outcome["original_up_misses"], outcome["recovered_original_up_misses"],
                          outcome["lost_original_correct_ups"], outcome["lost_original_correct_downs"],
                          outcome["correct"]), (1, 1, 0, 1, 3))


if __name__ == "__main__":
    unittest.main()
