"""Tests for causal ranks and the equal-prior TX directional comparison."""
import unittest
from datetime import date,timedelta

import numpy as np
from scripts import tx_direction_data as data, tx_direction_balanced as model


class BalancedDirectionTests(unittest.TestCase):
    def test_rank_uses_preceding_features_without_labels(self):
        rows=[]
        for i in range(24):
            day=date(2019,5,1)+timedelta(days=i)
            rows.append({"date":day.isoformat(),"contract":data.contract_at_close(day),"black_up":.49,
                         **{k:float(i) for k in data.FIELDS}})
        prefix=model.ranked_features(rows[:21])
        extended=model.ranked_features(rows)
        self.assertEqual(prefix[rows[20]["date"]],extended[rows[20]["date"]])
        ranks=prefix[rows[20]["date"]]
        self.assertGreater(ranks["smile_logit"],0.9)
        self.assertEqual(ranks["black_signal"],0)

    def test_equal_prior_boundary_is_distinct_from_empirical_probability(self):
        rows=[{"ranks":{"x":z},"up":label} for z,label in
              ((-2,0),(-1,0),(1,1),(1,1),(2,1),(2,1))]
        fitted=model.train(rows,("x",),.5)
        obs=[{"ranks":{"x":v}} for v in (-1.0,0.1,1.0)]
        p,h=model.infer(obs,fitted)
        self.assertEqual(fitted["prior"],4/6)
        np.testing.assert_array_equal(h,p>=fitted["prior"])
        np.testing.assert_array_equal(h,[False,True,True])

    def test_block_interval_is_zero_for_identical_sign_calls(self):
        y=np.array([0,1,0,1,0,1])
        calls=np.array([True,True,False,True,False,False])
        out=model.balanced_intervals(y,{"v3_direction":calls,"identical":calls})
        self.assertEqual(out["identical"],[0.,0.])


if __name__=="__main__":
    unittest.main()
