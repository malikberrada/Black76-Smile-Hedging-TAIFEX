import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import tx_direction_data as data, tx_direction_markets as markets
from scripts import tx_direction_optimized as model, tx_direction_refresh as refresh


class DirectionRefreshTests(unittest.TestCase):
    def test_threshold_compares_the_best_control_separately_for_each_direction(self):
        z = np.array([4., 1., 3., 3., 0., 2., 5., 6.])
        y = np.array([1, 0, 1, 0, 0, 0, 1, 1], dtype=bool)
        black = {"upper":z >= 1, "lower":z >= 5}
        quality, cut = refresh.mix_cut(z, y, black)
        def objective(t):
            h = z >= t
            up, down = h[y].sum(), (~h[~y]).sum()
            u = (up - max(p[y].sum() for p in black.values()))/y.sum()
            d = (down - max((~p[~y]).sum() for p in black.values()))/(~y).sum()
            return (min(u,d), u+d, up+down)
        scores = np.unique(z)
        candidates = (scores[1:]+scores[:-1])/2
        self.assertEqual(quality, max(map(objective,candidates)))
        self.assertEqual(quality, objective(cut))

    def test_calibrated_profile_rejects_its_own_selection_period(self):
        path = data.ROOT / "reference" / "tx_direction_refresh" / "blend_selected.json"
        prof = json.loads(path.read_bytes())
        self.assertLess(prof["training_end"], prof["selection_end"])
        with self.assertRaisesRegex(ValueError,"model selection"):
            model.forecast([{"date":prof["selection_end"]}],prof)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaisesRegex(ValueError,"model selection"):
                model.evaluate(p,p,prof,p,"2022-11-01","2024-10-31")

    def test_prediction_needs_only_information_at_the_close(self):
        prof = json.loads((data.ROOT/"reference"/"tx_direction_refresh"/"blend_selected.json").read_bytes())
        days = ("2024-11-01", "2024-11-04", "2024-11-05")
        features = [dict(date=d,contract="202411",close=100+i,vol_source="option_slice",previous_move=1,
                         black_up=.49,smile_up=.52,**dict.fromkeys(data.FIELDS,.1)) for i,d in enumerate(days)]
        cash = [dict(date=d,contract="202411",cash_close=100+i,wing_imbalance=.2,volume_imbalance=.1)
                for i,d in enumerate(days)]
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            data.dump_csv(p/"features.csv",data.ASOF_COLUMNS,features[:2])
            data.dump_csv(p/"market_signals.csv",markets.SIGNALS,cash[:2])
            previous = model.predict(p,p,days[1],prof)
            self.assertIn("black_matched_call",previous)
            self.assertIn("v3_direction_call",previous)
            data.dump_csv(p/"features.csv",data.ASOF_COLUMNS,features)
            data.dump_csv(p/"market_signals.csv",markets.SIGNALS,[*cash[:2],dict(cash[2],cash_close=-1)])
            (p/"outcomes.csv").write_text("future labels unavailable",encoding="utf-8")
            self.assertEqual(previous,model.predict(p,p,days[1],prof))

    def test_quarterly_schedule_and_forward_settlement(self):
        self.assertEqual(refresh.quarter_start("2023-01-30"),"2022-11-01")
        self.assertEqual(refresh.quarter_start("2023-02-01"),"2023-02-01")
        with self.assertRaisesRegex(ValueError,"forward"):
            refresh.actual([dict(date="2024-11-01",next_date="2024-11-01",up=1)])


if __name__ == "__main__":
    unittest.main()
