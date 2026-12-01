import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original, tx_direction_frequency as frequency
from scripts import (
    tx_direction_sessions as sessions,
    tx_direction_snapshots as snapshots,
    tx_session_signals as signals,
)


class DirectionFrequencyTests(unittest.TestCase):
    def test_frequency_bound_and_prefix(self):
        scores = np.array([0.6, 0.6, 0.7, 0.7, 0.1, 0.1, 0.3, 0.25, 0.75, 0.8, 0.65, 0.9])
        reference = np.array([0.0, 1.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.0])
        hard = frequency.track(scores, reference, 0.5, 0.04, 1)
        self.assertLessEqual(np.abs(np.cumsum(hard - reference)).max(), 1)
        for i in range(1, len(scores) + 1):
            np.testing.assert_array_equal(frequency.track(scores[:i], reference[:i], 0.5, 0.04, 1), hard[:i])

    def test_prediction_without_outcomes(self):
        ref = frequency.REFERENCE
        profile = json.loads((ref / "profile.json").read_bytes())
        freq = json.loads((ref / "frequency.json").read_bytes())
        daily = original.records(ref / "subsequent_forecasts.csv")
        extras = signals.bundled("subsequent.csv")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshots.unpack("recent", root, splits=("test",), files=("features.csv", "market_signals.csv"))
            folder = root / "test"
            self.assertFalse((folder / "outcomes.csv").exists())
            for i in (0, 126, 252, len(daily) - 1):
                expected = daily[i]
                call = frequency.predict(folder, extras, expected["date"], profile, freq)
                self.assertEqual(call, {k: expected[k] for k in call})
            # The final origin is pending in the archive and must still receive a call.
            self.assertIn(
                "smile_frequency_single_call", frequency.predict(folder, extras, "2026-11-30", profile, freq)
            )
            with self.assertRaisesRegex(ValueError, "follow"):
                frequency.predict(folder, extras, "2024-10-30", profile, freq)
            with self.assertRaisesRegex(ValueError, "No TX forecast origin"):
                frequency.predict(folder, extras, "2026-11-29", profile, freq)

    def test_fit_refuses_future_label(self):
        late = {"date": "2024-10-30", "next_date": "2024-11-01"}
        with self.assertRaisesRegex(ValueError, "finish"):
            frequency.fit({}, [late], {late["date"]: late}, {})
        with self.assertRaisesRegex(ValueError, "end"):
            sessions.fit([late], {late["date"]: late}, {}, {})


if __name__ == "__main__":
    unittest.main()
