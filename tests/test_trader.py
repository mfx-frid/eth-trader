"""Offline tests for coinbase_trader_v3 risk gates and hard stop-losses.
Run: py -m unittest discover -s tests -v
"""

import os
import sys
import types
import unittest

# Stub third-party packages if not installed locally so tests stay 100% offline.
for _mod in (
    "requests", "yfinance", "anthropic", "jwt",
    "cryptography", "cryptography.hazmat", "cryptography.hazmat.primitives",
    "cryptography.hazmat.primitives.asymmetric", "cryptography.hazmat.backends",
):
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except ImportError:
            _stub = types.ModuleType(_mod)
            if _mod == "cryptography.hazmat.primitives":
                _stub.hashes = types.SimpleNamespace()
                _stub.serialization = types.SimpleNamespace()
            elif _mod == "cryptography.hazmat.primitives.asymmetric":
                _stub.ec = types.SimpleNamespace()
            elif _mod == "cryptography.hazmat.backends":
                _stub.default_backend = lambda: None
            sys.modules[_mod] = _stub

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import coinbase_trader_v3 as cb  # noqa: E402


def fresh_portfolio(balance=5000.0):
    return {
        "eur_balance":    balance,
        "holdings":       {},
        "pending_orders": [],
        "total_trades":   0,
        "total_pnl":      0.0,
    }


PASS_GATE = {
    "verdict":      "PASS",
    "reasons":      "",
    "stop":         95.0,
    "size_new_eur": 1000.0,
}

BLOCK_GATE = {
    "verdict":      "BLOCK",
    "reasons":      "time machine: stop first as often as target",
    "stop":         95.0,
    "size_new_eur": 1000.0,
}


class RiskGatedBuy(unittest.TestCase):
    def test_blocks_when_shadow_verdict_is_block(self):
        p = fresh_portfolio()
        t = cb.simulate_trade("BUY", 8, "SOL-EUR", 100.0, p, macd_hist=0.5, shadow_result=BLOCK_GATE)
        self.assertEqual(t["qty"], 0.0)
        self.assertIn("Blocked by risk gate", t["note"])
        self.assertEqual(p["eur_balance"], 5000.0)
        self.assertEqual(p["holdings"], {})

    def test_blocks_when_shadow_unavailable(self):
        p = fresh_portfolio()
        t = cb.simulate_trade("BUY", 8, "SOL-EUR", 100.0, p, macd_hist=0.5, shadow_result=None)
        self.assertEqual(t["qty"], 0.0)
        self.assertIn("unavailable", t["note"])

    def test_passes_uses_min_of_risk_size_and_live_cap_and_stores_stop(self):
        p = fresh_portfolio(5000.0)
        # live_cap = 5000 * 0.15 * 0.8 = 600.0; risk_size = 1000.0 -> budget = 600 -> tranche = 200
        t = cb.simulate_trade("BUY", 8, "SOL-EUR", 100.0, p, macd_hist=0.5, shadow_result=PASS_GATE)
        self.assertAlmostEqual(t["eur_value"], 200.0)
        self.assertAlmostEqual(t["qty"], 2.0)
        h = p["holdings"]["SOL-EUR"]
        self.assertEqual(h["stop_loss"], 95.0)
        self.assertEqual(h["peak_price"], 100.0)
        self.assertEqual(len(p["pending_orders"]), 2)

    def test_risk_size_smaller_than_live_cap_caps_budget(self):
        p = fresh_portfolio(5000.0)
        tight_gate = dict(PASS_GATE, size_new_eur=300.0)  # smaller than 600 live cap -> tranche = 100
        t = cb.simulate_trade("BUY", 8, "SOL-EUR", 100.0, p, macd_hist=0.5, shadow_result=tight_gate)
        self.assertAlmostEqual(t["eur_value"], 100.0)
        self.assertAlmostEqual(t["qty"], 1.0)


class HardStopLoss(unittest.TestCase):
    def test_triggers_sell_when_price_hits_stop_and_cancels_pending_rungs(self):
        p = fresh_portfolio(4000.0)
        p["holdings"]["SOL-EUR"] = {"qty": 10.0, "avg_buy": 100.0, "stop_loss": 95.0, "peak_price": 100.0}
        p["pending_orders"] = [
            {"product": "SOL-EUR", "qty": 5.0, "limit_price": 98.0},
            {"product": "BTC-EUR", "qty": 0.01, "limit_price": 40000.0},
        ]
        events = cb.check_stop_losses(p, prices={"SOL-EUR": 94.0})
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["pnl"], -60.0)
        self.assertAlmostEqual(p["eur_balance"], 4940.0)
        self.assertAlmostEqual(p["total_pnl"], -60.0)
        self.assertEqual(p["holdings"]["SOL-EUR"]["qty"], 0.0)
        # Only SOL pending order cancelled; BTC preserved
        self.assertEqual([o["product"] for o in p["pending_orders"]], ["BTC-EUR"])

    def test_does_not_trigger_above_stop(self):
        p = fresh_portfolio(4000.0)
        p["holdings"]["SOL-EUR"] = {"qty": 10.0, "avg_buy": 100.0, "stop_loss": 95.0, "peak_price": 100.0}
        events = cb.check_stop_losses(p, prices={"SOL-EUR": 96.0})
        self.assertEqual(events, [])
        self.assertEqual(p["holdings"]["SOL-EUR"]["qty"], 10.0)

    def test_trailing_stop_ratchets_up_in_profit_and_never_drops(self):
        p = fresh_portfolio(4000.0)
        p["holdings"]["SOL-EUR"] = {"qty": 10.0, "avg_buy": 100.0, "stop_loss": 95.0, "peak_price": 100.0}
        # Price rallies to 120 -> 5% trail = 114.0 (> 95.0), ratchets up
        self.assertEqual(cb.check_stop_losses(p, prices={"SOL-EUR": 120.0}), [])
        self.assertEqual(p["holdings"]["SOL-EUR"]["peak_price"], 120.0)
        self.assertEqual(p["holdings"]["SOL-EUR"]["stop_loss"], 114.0)
        # Price dips to 116 -> stop stays at 114 (never lowers)
        self.assertEqual(cb.check_stop_losses(p, prices={"SOL-EUR": 116.0}), [])
        self.assertEqual(p["holdings"]["SOL-EUR"]["stop_loss"], 114.0)
        # Price falls to 113 -> triggers trailing stop, locking +130 profit
        events = cb.check_stop_losses(p, prices={"SOL-EUR": 113.0})
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["pnl"], 130.0)
        self.assertAlmostEqual(p["eur_balance"], 5130.0)


if __name__ == "__main__":
    unittest.main()
