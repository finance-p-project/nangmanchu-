import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.env import PortfolioEnv
from src.strategies import equal_weights


class PortfolioEnvTest(unittest.TestCase):
    def setUp(self):
        self.market = SimpleNamespace(
            dates=pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-14", "2025-01-15"]),
            tickers=("B", "C", "A"),
            open=[[100, 100, 100], [104, 96, 100], [110, 90, 100], [120, 83, 100]],
            close=[[102, 97, 100], [105, 95, 100], [112, 88, 100], [121, 81, 100]],
        )
        self.trading = {
            "initial_cash": 303,
            "cost_one_way": 0.01,
            "rebalance": "weekly",
            "rebalance_weekday": 0,
            "decision_price": "prev_close",
            "execution_price": "next_open",
            "long_only": True,
            "allow_cash": False,
        }

    def test_two_week_run_matches_hand_calculation(self):
        def observe(row, previous_weights):
            return row, previous_weights

        env = PortfolioEnv(self.market, self.trading, observation_at=observe)
        weights = equal_weights(3)
        row, previous_weights = env.reset()
        self.assertEqual(row, 0)
        np.testing.assert_array_equal(previous_weights, [0, 0, 0])

        (row, previous_weights), contributions, done, info = env.step(weights)
        self.assertFalse(done)
        self.assertEqual(row, 2)
        np.testing.assert_allclose(previous_weights, np.array([105, 95, 100]) / 300)
        self.assertEqual(info["tickers"], ("B", "C", "A"))
        self.assertEqual(info["end_date"], pd.Timestamp("2025-01-14"))
        self.assertEqual(info["end_price"], "open")
        np.testing.assert_allclose(info["trade_values"], [100, 100, 100])
        np.testing.assert_allclose(info["cost_by_asset"], [1, 1, 1])
        np.testing.assert_allclose(contributions, np.array([9, -11, -1]) / 303)
        np.testing.assert_allclose(info["daily_equity"], [299, 300])
        self.assertAlmostEqual(info["end_equity"], 300)
        self.assertAlmostEqual(contributions.sum(), info["net_return"])

        obs, contributions, done, terminal = env.step(weights)
        self.assertTrue(done)
        self.assertIsNone(obs)
        self.assertEqual(terminal["execution_date"], pd.Timestamp("2025-01-14"))
        self.assertEqual(terminal["end_price"], "close")
        target = 298.8 / 2.99
        np.testing.assert_allclose(terminal["trade_values"], target - np.array([110, 90, 100]))
        self.assertAlmostEqual(terminal["start_equity"], info["end_equity"])
        self.assertAlmostEqual(terminal["end_equity"] + terminal["cost"], 300)
        self.assertAlmostEqual(contributions.sum(), terminal["net_return"])
        self.assertEqual(len(terminal["daily_equity"]), 2)
        self.assertAlmostEqual(terminal["daily_equity"].iloc[-1], terminal["end_equity"])
        with self.assertRaises(RuntimeError):
            env.step(weights)
        env.reset()
        self.assertAlmostEqual(env.step(weights)[3]["start_equity"], 303)

    def test_period_and_tbd_schedule(self):
        trading = dict(self.trading, cost_one_way=0, rebalance_weekday="TBD")
        with self.assertRaisesRegex(ValueError, "rebalance_weekday"):
            PortfolioEnv(self.market, trading)
        env = PortfolioEnv(self.market, trading, period_indices=[0, 1], rebalance_weekday=0)
        env.reset()
        _, contributions, done, info = env.step(equal_weights(3))
        self.assertTrue(done)
        self.assertEqual(info["end_date"], pd.Timestamp("2025-01-07"))
        self.assertEqual(info["cost"], 0)
        self.assertAlmostEqual(contributions.sum(), 0)

    def test_holiday_deferral_crosses_period_boundary(self):
        env = PortfolioEnv(self.market, self.trading, period_indices=[2, 3])
        env.reset()
        _, _, done, info = env.step(equal_weights(3))
        self.assertTrue(done)
        self.assertEqual(info["execution_date"], pd.Timestamp("2025-01-14"))

    def test_invalid_weights_do_not_advance(self):
        env = PortfolioEnv(self.market, self.trading)
        env.reset()
        for weights in ([0.4, 0.4, 0.4], [-0.1, 0.6, 0.5], [1, 0], [np.nan, 0, 1]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                env.step(weights)
        _, _, _, info = env.step(equal_weights(3))
        self.assertEqual(info["execution_date"], pd.Timestamp("2025-01-06"))

    def test_baseline_supports_both_pilot_and_full_universe(self):
        np.testing.assert_allclose(equal_weights(3), [1 / 3] * 3)
        np.testing.assert_allclose(equal_weights(10), [0.1] * 10)
        with self.assertRaises(ValueError):
            equal_weights(0)
