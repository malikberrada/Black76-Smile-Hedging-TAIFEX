from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import tx_direction_data as data, tx_direction_markets as markets
from scripts import tx_direction_joint as joint, tx_direction_optimized as model


class JointDirectionTests(unittest.TestCase):
    def test_comparison_requires_a_gain_in_each_class(self):
        self.assertEqual(joint.margin(1036, 645, 960, 716, 1799, 1476), (76/1799, -71/1476))
        self.assertGreater(min(joint.margin(961, 717, 960, 716, 1799, 1476)), 0.)
        self.assertEqual(min(joint.margin(960, 800, 960, 716, 1799, 1476)), 0.)
        with self.assertRaises(ValueError):
            joint.margin(1, 0, 0, 0, 1, 0)

    def test_evidence_uses_each_completed_period_once(self):
        def block(era, kind, start, end):
            return {"era":era, "kind":kind, "start":start, "end":end}
        a = block("a","development","2007-07-01","2008-12-31")
        b = block("b","development","2010-07-01","2011-12-31")
        full = block("a","track","2009-01-01","2011-12-31")
        later = block("b","track","2012-01-01","2014-12-31")
        self.assertEqual(joint.prior_blocks([b,later,full,a],"2012-01-01"), [a,full])
        with self.assertRaises(ValueError):
            joint.prior_blocks([full,full],"2012-01-01")

    def test_trailing_score_percentile_orders_ties_and_handles_empty_history(self):
        w = np.array([1.])
        x = np.array([[1.], [0.]])
        past = np.array([[[-1.],[1.],[7.]], [[9.],[9.],[9.]]])
        valid = np.array([[True,True,False],[False,False,False]])
        got = joint.score_ranks(x,past,valid,valid.sum(axis=1),w,np.array([-1.,0.,1.]))
        np.testing.assert_allclose(got, [(1.5 + 24*5/6)/26, .5])

    def test_normal_prediction_uses_only_quotes_through_origin(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            days=["2009-01-05","2009-01-06","2009-01-07"]
            fs=[dict(date=d,contract="200901",close=100+i,vol_source="option_slice",previous_move=1,
                     black_up=.48,smile_up=.51,**dict.fromkeys(data.FIELDS,.1)) for i,d in enumerate(days)]
            ms=[dict(date=d,contract="200901",cash_close=100+i,wing_imbalance=.1,volume_imbalance=.2) for i,d in enumerate(days)]
            profile_path=data.ROOT/"reference"/"tx_direction_joint"/"independent_profile.json"
            import json
            profile=json.loads(profile_path.read_bytes())
            def write(f, m):
                data.dump_csv(folder/"features.csv",data.ASOF_COLUMNS,f)
                data.dump_csv(folder/"market_signals.csv",markets.SIGNALS,m)
            write(fs[:2],ms[:2])
            before=model.predict(folder,folder,days[1],profile)
            write(fs,ms[:2]+[dict(ms[-1],cash_close=-1)])
            (folder/"outcomes.csv").write_text("unavailable future labels")
            self.assertEqual(before,model.predict(folder,folder,days[1],profile))
            with self.assertRaises(ValueError):
                joint.forecast([{"date":"2008-12-31"}],profile)


if __name__ == "__main__":
    unittest.main()
