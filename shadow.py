"""
shadow.py — shadow-mode checks for the crypto trader. Logs only, never trades.

For every ticker on every run it records what three proposed upgrades would say
about buying now, next to what the live bot actually did:

  1. Time Machine: replays the next N days 10,000 times, each day drawn from the
     coin's own last 60 completed daily candles, and counts how often the target
     or the stop is hit first. It also re-runs the same stop/target on every past
     day the bot's setup (MACD histogram > 0) fired.
  2. Max-loss sizing: the position that loses at most MAX_LOSS_PCT of equity if
     the stop hits, next to what the live bot would spend.
  3. Risk checks: reward:risk of at least MIN_RR, and today's realised loss
     within MAX_DAILY_LOSS_PCT of equity.

Results are appended to shadow_log.csv. The live trading logic is untouched.
"""

import csv
import datetime
import os
import random

SHADOW_LOG         = "shadow_log.csv"
HISTORY_DAYS       = 300    # Coinbase returns up to 350 candles per request
SAMPLE_DAYS        = 60     # completed daily candles the Time Machine draws from
RUNS               = 10_000
MAX_LOSS_PCT       = 0.01   # lose at most 1% of equity if the stop hits
MAX_DAILY_LOSS_PCT = 0.02   # no new buys after a 2% realised loss today
MIN_RR             = 1.0    # target distance must be at least the stop distance
ATR_STOP_MULT      = 2.0    # stop when Claude gives none: 2 x ATR-14 below entry
HORIZON_DAYS       = {"short": 5, "medium": 14, "long": 30}

FIELDS = [
    "timestamp", "product", "live_action", "confidence", "price",
    "stop", "stop_src", "target", "target_src", "horizon_days", "reward_risk",
    "tm_target_pct", "tm_stop_pct", "tm_neither_pct",
    "hist_n", "hist_target_pct", "hist_stop_pct",
    "equity_eur", "max_loss_eur", "size_live_eur", "size_new_eur",
    "realised_today_eur", "verdict", "reasons",
]


def atr(candles: list[dict], period: int = 14) -> float:
    trs = []
    for prev, c in zip(candles, candles[1:]):
        h, l, pc = float(c["high"]), float(c["low"]), float(prev["close"])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    tail = trs[-period:]
    return sum(tail) / len(tail) if tail else 0.0


def plan(price: float, rec: dict, candles: list[dict]) -> dict:
    """Entry, stop, target and horizon: Claude's levels when they make sense, else defaults."""
    stop, stop_src = rec.get("stop_loss"), "claude"
    if not isinstance(stop, (int, float)) or not 0 < stop < price:
        gap = min(max(ATR_STOP_MULT * atr(candles), price * 0.01), price * 0.5)
        stop, stop_src = price - gap, "atr"
    target, target_src = rec.get("price_target"), "claude"
    if not isinstance(target, (int, float)) or target <= price:
        target, target_src = price + (price - stop), "1R"
    horizon = next((d for k, d in HORIZON_DAYS.items()
                    if str(rec.get("time_horizon", "")).startswith(k)), 14)
    return {"entry": price, "stop": stop, "target": target, "horizon": horizon,
            "stop_src": stop_src, "target_src": target_src}


def _ratios(candles: list[dict]) -> list[tuple]:
    """Each day's high, low and close relative to the previous close."""
    out = []
    for prev, c in zip(candles, candles[1:]):
        pc = float(prev["close"])
        out.append((float(c["high"]) / pc, float(c["low"]) / pc, float(c["close"]) / pc))
    return out


def _first_hit(steps, entry: float, stop: float, target: float) -> str:
    """Walk daily ratios from entry. If one day touches both, count the stop (worst case)."""
    price = entry
    for hi, lo, cl in steps:
        if price * lo <= stop:
            return "stop"
        if price * hi >= target:
            return "target"
        price *= cl
    return "neither"


def time_machine(candles: list[dict], p: dict, seed: str, runs: int = RUNS) -> dict:
    pool   = _ratios(candles[-(SAMPLE_DAYS + 1):])
    rng    = random.Random(seed)
    counts = {"target": 0, "stop": 0, "neither": 0}
    for _ in range(runs):
        steps = [rng.choice(pool) for _ in range(p["horizon"])]
        counts[_first_hit(steps, p["entry"], p["stop"], p["target"])] += 1
    return {k: v / runs for k, v in counts.items()}


def history(candles: list[dict], p: dict, macd_fn) -> tuple[int, dict]:
    """Same stop/target distances on every past day with MACD hist > 0 (no look-ahead)."""
    closes    = [float(c["close"]) for c in candles]
    ratios    = _ratios(candles)          # ratios[i]: day i+1 relative to day i
    stop_pct  = p["stop"] / p["entry"]
    tgt_pct   = p["target"] / p["entry"]
    counts    = {"target": 0, "stop": 0, "neither": 0}
    for i in range(len(candles) - p["horizon"]):
        hist = macd_fn(closes[: i + 1])["hist"]
        if hist is None or hist <= 0:
            continue
        entry = closes[i]
        steps = ratios[i: i + p["horizon"]]
        counts[_first_hit(steps, entry, entry * stop_pct, entry * tgt_pct)] += 1
    return sum(counts.values()), counts


def realised_today(log_file: str, today: str) -> float:
    """Sum of today's realised P&L in the crypto log. v3 rows have 26 columns
    with trade_pnl at index 17; the file header is from v2, so read by position."""
    total = 0.0
    if not os.path.isfile(log_file):
        return total
    with open(log_file, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) == 26 and row[0].startswith(today):
                try:
                    total += float(row[17] or 0)
                except ValueError:
                    pass
    return total


def evaluate(market: dict, rec: dict, candles: list[dict], portfolio: dict,
             macd_fn, max_position: float, log_file: str,
             shadow_log: str = SHADOW_LOG) -> dict:
    done  = candles[:-1]                  # drop today's unfinished candle
    now   = datetime.datetime.now()
    today = now.strftime("%Y-%m-%d")
    p     = plan(market["current_price"], rec, done)
    tm    = time_machine(done, p, seed=f"{market['product']}-{today}")
    hist_n, hist = history(done, p, macd_fn)

    equity   = portfolio["eur_balance"] + sum(
        h["qty"] * h["avg_buy"] for h in portfolio["holdings"].values())
    max_loss = equity * MAX_LOSS_PCT
    size_new = min(max_loss / (p["entry"] - p["stop"]) * p["entry"],
                   portfolio["eur_balance"])
    size_live = portfolio["eur_balance"] * max_position * (rec.get("confidence", 0) / 10)
    rr        = (p["target"] - p["entry"]) / (p["entry"] - p["stop"])
    day_pnl   = realised_today(log_file, today)

    reasons = []
    if tm["target"] <= tm["stop"]:
        reasons.append("time machine: stop first as often as target")
    if round(rr, 6) < MIN_RR:
        reasons.append(f"reward:risk {rr:.2f} below {MIN_RR}")
    if day_pnl <= -equity * MAX_DAILY_LOSS_PCT:
        reasons.append(f"daily loss limit hit (EUR {day_pnl:.2f})")

    pct = lambda x: round(100 * x, 1)
    row = {
        "timestamp":          now.strftime("%Y-%m-%d %H:%M"),
        "product":            market["product"],
        "live_action":        rec.get("action"),
        "confidence":         rec.get("confidence"),
        "price":              round(p["entry"], 6),
        "stop":               round(p["stop"], 6),
        "stop_src":           p["stop_src"],
        "target":             round(p["target"], 6),
        "target_src":         p["target_src"],
        "horizon_days":       p["horizon"],
        "reward_risk":        round(rr, 2),
        "tm_target_pct":      pct(tm["target"]),
        "tm_stop_pct":        pct(tm["stop"]),
        "tm_neither_pct":     pct(tm["neither"]),
        "hist_n":             hist_n,
        "hist_target_pct":    pct(hist["target"] / hist_n) if hist_n else "",
        "hist_stop_pct":      pct(hist["stop"] / hist_n) if hist_n else "",
        "equity_eur":         round(equity, 2),
        "max_loss_eur":       round(max_loss, 2),
        "size_live_eur":      round(size_live, 2),
        "size_new_eur":       round(size_new, 2),
        "realised_today_eur": round(day_pnl, 2),
        "verdict":            "BLOCK" if reasons else "PASS",
        "reasons":            "; ".join(reasons),
    }
    new_file = not os.path.isfile(shadow_log) or os.path.getsize(shadow_log) == 0
    with open(shadow_log, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row
