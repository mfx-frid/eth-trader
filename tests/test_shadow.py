"""Offline tests for shadow.py. Run: py -m unittest discover -s tests -v"""

import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import shadow  # noqa: E402


def candles_from_closes(closes, spread=0.01):
    """Daily candles whose high/low sit `spread` above/below the close."""
    return [{"close": c, "high": c * (1 + spread), "low": c * (1 - spread)} for c in closes]


def macd_always(hist):
    return lambda closes: {"hist": hist}


PORTFOLIO = {"eur_balance": 900.0, "holdings": {"SOL-EUR": {"qty": 1.0, "avg_buy": 100.0}}}


class FirstHit(unittest.TestCase):
    def test_target(self):
        self.assertEqual(shadow._first_hit([(1.06, 0.99, 1.05)], 100, 95, 105), "target")

    def test_stop(self):
        self.assertEqual(shadow._first_hit([(1.01, 0.94, 0.95)], 100, 95, 105), "stop")

    def test_both_same_day_counts_as_stop(self):
        self.assertEqual(shadow._first_hit([(1.10, 0.90, 1.0)], 100, 95, 105), "stop")

    def test_neither(self):
        self.assertEqual(shadow._first_hit([(1.01, 0.99, 1.0)] * 5, 100, 95, 105), "neither")

    def test_moves_compound_from_previous_close(self):
        # Day 1 closes at 103; day 2 high is +2% of 103 = 105.06 (only true if compounded)
        steps = [(1.03, 1.0, 1.03), (1.02, 0.99, 1.0)]
        self.assertEqual(shadow._first_hit(steps, 100, 95, 105), "target")


class Plan(unittest.TestCase):
    candles = candles_from_closes([100.0] * 30, spread=0.02)   # ATR = 4

    def test_uses_claude_levels(self):
        p = shadow.plan(100, {"stop_loss": 90, "price_target": 120,
                              "time_horizon": "short-term (days)"}, self.candles)
        self.assertEqual((p["stop"], p["target"], p["horizon"]), (90, 120, 5))
        self.assertEqual((p["stop_src"], p["target_src"]), ("claude", "claude"))

    def test_falls_back_to_atr_stop_and_1r_target(self):
        p = shadow.plan(100, {"stop_loss": None, "price_target": None}, self.candles)
        self.assertAlmostEqual(p["stop"], 92.0)     # 100 - 2 x ATR(4)
        self.assertAlmostEqual(p["target"], 108.0)  # 1R above entry
        self.assertEqual((p["stop_src"], p["target_src"], p["horizon"]), ("atr", "1R", 14))

    def test_rejects_stop_above_price_and_target_below(self):
        p = shadow.plan(100, {"stop_loss": 101, "price_target": 99}, self.candles)
        self.assertEqual((p["stop_src"], p["target_src"]), ("atr", "1R"))

    def test_flat_market_still_has_a_stop_gap(self):
        flat = candles_from_closes([100.0] * 30, spread=0.0)
        p = shadow.plan(100, {}, flat)
        self.assertAlmostEqual(p["stop"], 99.0)     # 1% minimum distance


class TimeMachine(unittest.TestCase):
    p = {"entry": 100, "stop": 95, "target": 105, "horizon": 14}

    def test_rising_market_hits_target(self):
        up = candles_from_closes([100 * 1.02 ** i for i in range(70)], spread=0.005)
        tm = shadow.time_machine(up, self.p, seed="x", runs=500)
        self.assertEqual(tm["target"], 1.0)

    def test_falling_market_hits_stop(self):
        down = candles_from_closes([100 * 0.98 ** i for i in range(70)], spread=0.005)
        tm = shadow.time_machine(down, self.p, seed="x", runs=500)
        self.assertEqual(tm["stop"], 1.0)

    def test_same_seed_same_answer(self):
        mixed = candles_from_closes([100 + (5 if i % 3 else -5) for i in range(70)])
        a = shadow.time_machine(mixed, self.p, seed="ETH-EUR-2026-11-28", runs=1000)
        b = shadow.time_machine(mixed, self.p, seed="ETH-EUR-2026-11-28", runs=1000)
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(a.values()), 1.0)


class History(unittest.TestCase):
    up = candles_from_closes([100 * 1.02 ** i for i in range(40)], spread=0.005)
    p  = {"entry": 100, "stop": 95, "target": 105, "horizon": 5}

    def test_counts_every_day_with_full_horizon_when_setup_fires(self):
        n, counts = shadow.history(self.up, self.p, macd_always(1.0))
        self.assertEqual(n, 35)                 # 40 candles minus a 5-day horizon
        self.assertEqual(counts["target"], 35)

    def test_skips_days_without_setup(self):
        n, _ = shadow.history(self.up, self.p, macd_always(-1.0))
        self.assertEqual(n, 0)

    def test_no_look_ahead(self):
        seen = []
        def spy(closes):
            seen.append(len(closes))
            return {"hist": 1.0}
        shadow.history(self.up, self.p, spy)
        self.assertEqual(seen, list(range(1, 36)))


class RealisedToday(unittest.TestCase):
    def test_sums_v3_rows_from_today_only(self):
        def row(ts, pnl):
            r = [""] * 26
            r[0], r[17] = ts, pnl
            return r
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "log.csv")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["v2 header"] * 25)
                w.writerow(row("2026-11-28 10:00", "-12.5"))
                w.writerow(row("2026-11-28 12:00", "4"))
                w.writerow(row("2026-11-27 12:00", "-100"))
                w.writerow(["2026-11-28 13:00"] + [""] * 24)   # old 25-column row
            self.assertAlmostEqual(shadow.realised_today(path, "2026-11-28"), -8.5)

    def test_missing_file_is_zero(self):
        self.assertEqual(shadow.realised_today("no-such-file.csv", "2026-11-28"), 0.0)


class Evaluate(unittest.TestCase):
    def run_eval(self, rec, closes, log_rows=()):
        with tempfile.TemporaryDirectory() as d:
            log, out = os.path.join(d, "log.csv"), os.path.join(d, "shadow.csv")
            with open(log, "w", newline="") as f:
                csv.writer(f).writerows(log_rows)
            market = {"product": "SOL-EUR", "current_price": closes[-1]}
            row = shadow.evaluate(market, rec, candles_from_closes(closes), PORTFOLIO,
                                  macd_always(1.0), 0.15, log, shadow_log=out)
            with open(out, newline="") as f:
                written = list(csv.DictReader(f))
        return row, written

    def test_sizing_and_log_row(self):
        rec = {"action": "BUY", "confidence": 8, "stop_loss": 95, "price_target": 110}
        row, written = self.run_eval(rec, [100.0] * 80)
        self.assertEqual(row["equity_eur"], 1000.0)      # 900 cash + 1 x 100 cost
        self.assertEqual(row["max_loss_eur"], 10.0)      # 1% of equity
        self.assertEqual(row["size_new_eur"], 200.0)     # 10 / (100-95) x 100
        self.assertEqual(row["size_live_eur"], 108.0)    # 900 x 0.15 x 0.8
        self.assertEqual(row["reward_risk"], 2.0)
        self.assertEqual(len(written), 1)
        self.assertEqual(written[0]["product"], "SOL-EUR")

    def test_blocks_poor_reward_risk(self):
        rec = {"action": "BUY", "confidence": 8, "stop_loss": 90, "price_target": 105}
        row, _ = self.run_eval(rec, [100.0] * 80)
        self.assertEqual(row["verdict"], "BLOCK")
        self.assertIn("reward:risk 0.50", row["reasons"])

    def test_exact_one_to_one_passes_reward_risk(self):
        rec = {"action": "BUY", "confidence": 8, "stop_loss": None, "price_target": None}
        row, _ = self.run_eval(rec, [64.48 + (0.7 if i % 2 else -0.7) for i in range(80)])
        self.assertNotIn("reward:risk", row["reasons"])

    def test_blocks_when_stop_comes_first_in_a_falling_market(self):
        rec = {"action": "BUY", "confidence": 8}
        closes = [200 * 0.98 ** i for i in range(80)]
        row, _ = self.run_eval(rec, closes)
        self.assertEqual(row["verdict"], "BLOCK")
        self.assertIn("time machine", row["reasons"])

    def test_blocks_after_daily_loss_limit(self):
        today = __import__("datetime").datetime.now().strftime("%Y-%m-%d")
        loss = [""] * 26
        loss[0], loss[17] = f"{today} 08:00", "-25"            # > 2% of EUR 1000
        rec = {"action": "BUY", "confidence": 8, "stop_loss": 95, "price_target": 110}
        row, _ = self.run_eval(rec, [100.0] * 80, log_rows=[loss])
        self.assertIn("daily loss limit", row["reasons"])


if __name__ == "__main__":
    unittest.main()
