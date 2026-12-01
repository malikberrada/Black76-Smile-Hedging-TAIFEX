"""Check cutoff chronology, date alignment and data availability for the TX direction extension."""
import csv
import json
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import tx_direction_markets as markets, tx_direction_optimized as model
from scripts import tx_direction_data as data


class MarketDirectionTests(unittest.TestCase):
    def test_no_strike_extrapolation(self):
        book = {99: 5.0, 103: 2.0}
        self.assertEqual(markets.interpolated_mid(book, 99), 5.0)
        self.assertEqual(markets.interpolated_mid(book, 101), 3.5)
        self.assertIsNone(markets.interpolated_mid(book, 104))
        self.assertIsNone(markets.imbalance(None, 1.0))
        self.assertIsNone(markets.imbalance(0.0, 0.0))

    def test_rank_uses_prior_sessions_and_handles_missing_marks(self):
        history = deque([2.]*10, maxlen=20)
        self.assertEqual(model.previous_rank(None, history), 0.)
        self.assertEqual(model.previous_rank(2., history), 0.)
        self.assertAlmostEqual(model.previous_rank(1., history), -11/12)
        self.assertAlmostEqual(model.previous_rank(3., history), 12/13)

    def test_cash_closes_validate_symbols_dates_and_duplicates(self):
        row = {"stock_id": "TAIEX", "date": "2014-01-03", "close": 8100.25}
        def report(*rows):
            return markets.cash_report(json.dumps({"status": 200, "data": rows}), "2014-01-01", "2014-01-31")
        self.assertEqual(report(row)[0], {"2014-01-03": "8100.25"})
        for bad in ([row, row], [dict(row, stock_id="0050")], [dict(row, date="2014-02-01")]):
            with self.assertRaises(ValueError):
                report(*bad)

    def test_extra_session_and_future_outcome_cannot_change_prediction(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def base(day):
                return dict(date=day, contract="201501", close=100, vol_source="option_slice",
                            previous_move=1, black_up=.48, smile_up=.51, **dict.fromkeys(data.FIELDS, .1))
            def signal(day):
                return dict(date=day, contract="201501", cash_close="101", wing_imbalance=".05", volume_imbalance=".1")
            days = ["2015-01-05", "2015-01-06"]
            profile = {name: {"features": [model.BASIS], "weights": [1.], "intercept": 0., "cutoff": 0.}
                       for name in model.RULES}
            profile["training_end"] = "2014-12-31"
            data.dump_csv(folder / "features.csv", data.ASOF_COLUMNS, [base(days[0])])
            data.dump_csv(folder / "market_signals.csv", markets.SIGNALS, [signal(days[0])])
            before = model.predict(folder, folder, days[0], profile)
            rows = [base(d) for d in days]
            additions = [signal(d) for d in days]
            additions[-1]["cash_close"] = "-1"
            data.dump_csv(folder / "features.csv", data.ASOF_COLUMNS, rows)
            data.dump_csv(folder / "market_signals.csv", markets.SIGNALS, additions)
            (folder / "outcomes.csv").write_text("unreadable future outcome")
            self.assertEqual(before, model.predict(folder, folder, days[0], profile))
            additions[0]["contract"] = "201502"
            data.dump_csv(folder / "market_signals.csv", markets.SIGNALS, additions)
            with self.assertRaises(ValueError):
                model.predict(folder, folder, days[0], profile)

    def test_option_inputs_use_regular_session_and_origin_delivery(self):
        rows = [
            ["2014/01/03", "TXO", "201401", "Call", 100, 2, 4, 4, "Regular"],
            ["2014/01/03", "TXO", "201402", "Put", 97, 1, 7, 7, "Regular"],
            ["2014/01/03", "TXO", "201401", "Call", 100, 300, 9, 9, "After Hours"],
        ]
        headers = ["Date", "Contract", "Contract Month(Week)", "Call/Put", "Strike Price", "Volume",
                   "Best Bid", "Best Ask", "Trading Session"]
        day = "2014-01-03"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "quotes.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(headers)
                writer.writerows(rows)
            volume = {day: {"Call": 0, "Put": 0}}
            wings = {day: {"Call": {}, "Put": {}}}
            markets.option_signals(path, {day: {"contract": "201401", "close": 100}}, volume, wings)
            self.assertEqual(volume[day], {"Call": 2, "Put": 1})
            self.assertEqual(wings[day], {"Call": {100: 4}, "Put": {}})


if __name__ == "__main__":
    unittest.main()
