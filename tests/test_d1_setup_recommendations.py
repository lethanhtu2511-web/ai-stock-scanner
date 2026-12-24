import unittest

from scanner import _cap_setup_recommendations, _qualifies_setup_recommendation
from strategy_engine import BUY_SCORE, _make_result


class D1SetupRecommendationTests(unittest.TestCase):
    def test_configured_buy_score_is_78(self):
        self.assertEqual(BUY_SCORE, 78)
        self.assertEqual(
            _make_result(78, ["a", "b", "c", "d"], [], [], [])["signal"],
            "MUA",
        )

    def test_adaptive_high_conviction_can_be_d1_setup_without_realtime(self):
        self.assertTrue(_qualifies_setup_recommendation(
            adaptive={"status": "HIGH_CONVICTION_SETUP", "hard_risks": []},
            early_signal={"early_signal": "NONE", "early_score": 0, "early_risks": []},
            market_regime="BULLISH",
            risk_plan={"reward_risk": 2.2},
            liquidity_blockers=[],
            foreign={"foreign_net_ratio": None},
        ))

    def test_early_breakout_uses_configured_threshold_70(self):
        self.assertTrue(_qualifies_setup_recommendation(
            adaptive={"status": "SETUP_WATCH", "hard_risks": []},
            early_signal={"early_signal": "EARLY_BREAKOUT", "early_score": 70, "early_risks": []},
            market_regime="NEUTRAL",
            risk_plan={"reward_risk": 2.0},
            liquidity_blockers=[],
            foreign={"foreign_net_ratio": 0.0},
        ))

    def test_rr_liquidity_foreign_flow_and_market_are_hard_gates(self):
        base = dict(
            adaptive={"status": "HIGH_CONVICTION_SETUP", "hard_risks": []},
            early_signal={"early_signal": "NONE", "early_score": 0, "early_risks": []},
            market_regime="BULLISH",
            risk_plan={"reward_risk": 2.2},
            liquidity_blockers=[],
            foreign={"foreign_net_ratio": 0.0},
        )
        for overrides in (
            {"risk_plan": {"reward_risk": 1.99}},
            {"liquidity_blockers": ["GTGD thấp"]},
            {"foreign": {"foreign_net_ratio": -0.03}},
            {"market_regime": "BEARISH"},
            {"market_regime": "UNKNOWN"},
            {"adaptive": {"status": "HIGH_CONVICTION_SETUP", "hard_risks": ["Mất EMA50"]}},
        ):
            args = {**base, **overrides}
            self.assertFalse(_qualifies_setup_recommendation(**args))

    def test_live_price_weakness_or_chase_vetoes_setup(self):
        base = dict(
            adaptive={"status": "HIGH_CONVICTION_SETUP", "hard_risks": []},
            early_signal={"early_signal": "NONE", "early_score": 0, "early_risks": []},
            market_regime="BULLISH",
            risk_plan={"reward_risk": 2.2},
            liquidity_blockers=[],
            foreign={"foreign_net_ratio": 0.0},
        )
        self.assertFalse(_qualifies_setup_recommendation(**base, live_change_pct=-1.5))
        self.assertFalse(_qualifies_setup_recommendation(**base, live_change_pct=4.0))
        self.assertTrue(_qualifies_setup_recommendation(**base, live_change_pct=1.0))

    def test_only_three_distinct_setup_symbols_are_retained(self):
        rows = [
            {"symbol": f"T{i}", "signal": "SETUP", "score": 90-i, "reward_risk": 2.2}
            for i in range(5)
        ]
        _cap_setup_recommendations(rows, max_setup=3)
        self.assertEqual(sum(row["signal"] == "SETUP" for row in rows), 3)
        self.assertEqual(sum(row["signal"] == "WAIT" for row in rows), 2)
        self.assertTrue(all(row.get("recommendation_rank") for row in rows[:3]))


if __name__ == "__main__":
    unittest.main()
