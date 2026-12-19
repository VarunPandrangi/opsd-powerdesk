import unittest

import numpy as np
import pandas as pd

from src.day_ahead import features, profile_features, select_weight


class CutoffTests(unittest.TestCase):
    def test_forecast_day_cannot_influence_its_inputs(self):
        load = pd.Series(np.arange(720.), index=pd.date_range("2025-01-01", periods=720, freq="h"))
        before = features(load).tail(24)
        load.iloc[-24:] = 9999999
        pd.testing.assert_frame_equal(before, features(load).tail(24))

    def test_profile_respects_each_hour_cutoff(self):
        load = pd.Series(np.arange(720.), index=pd.date_range("2025-01-01", periods=720, freq="h"))
        expected = profile_features(load, features(load))
        for hour in (0, 7, 23):
            target = 696 + hour
            modified = load.copy()
            modified.iloc[target - 23:] = np.nan
            actual = profile_features(modified, features(modified))
            pd.testing.assert_series_equal(expected.iloc[target], actual.iloc[target])

    def test_blend_keeps_direct_model_on_ties(self):
        direct = np.array([2., 3.])
        other = direct + 4.
        self.assertEqual(select_weight(direct, direct, direct), 0)
        self.assertEqual(select_weight(direct + 1., direct, other), .25)
        self.assertEqual(select_weight(other, direct, other), 1.)

    def test_missing_timestamp_rejected(self):
        index = pd.to_datetime(["2025-01-01", "2025-01-02"])
        with self.assertRaisesRegex(ValueError, "consecutive"):
            features(pd.Series([1., 2.], index=index))
