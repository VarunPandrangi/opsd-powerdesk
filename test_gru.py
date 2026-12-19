import unittest

import numpy as np
import pandas as pd
import torch

from src.forecast import run_gru_backtest


class HourlyForecastTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"load": np.arange(217) + 1.0},
                                  index=pd.date_range("2025-01-01", periods=217, freq="h"))

    def test_incomplete_last_day(self):
        torch.manual_seed(42)
        test = self.frame.iloc[192:]
        result = run_gru_backtest(self.frame.iloc[:192], test)
        self.assertEqual(result.timestamp.tolist(), test.index.tolist())
        self.assertEqual(result.horizon.tolist(), list(range(1, 25)) + [1])
        self.assertTrue(np.isfinite(result.yhat).all())

    def test_gap_at_split(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            run_gru_backtest(self.frame.iloc[:192], self.frame.iloc[193:])
