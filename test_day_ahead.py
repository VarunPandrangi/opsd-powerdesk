import unittest

import numpy as np
import pandas as pd

from src.day_ahead import features


class CutoffTests(unittest.TestCase):
    def test_forecast_day_cannot_influence_its_inputs(self):
        load = pd.Series(np.arange(720.), index=pd.date_range("2025-01-01", periods=720, freq="h"))
        before = features(load).tail(24)
        load.iloc[-24:] = 9999999
        pd.testing.assert_frame_equal(before, features(load).tail(24))

    def test_missing_timestamp_rejected(self):
        index = pd.to_datetime(["2025-01-01", "2025-01-02"])
        with self.assertRaisesRegex(ValueError, "consecutive"):
            features(pd.Series([1., 2.], index=index))
