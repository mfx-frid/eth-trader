# CLAUDE.md — Matiss ETH Trader Project
> Specification file for Claude Code. Read this before touching any file.
> Last updated: December 30, 2026

---

## Project overview

An automated AI-powered paper trading system that analyses crypto and US stock markets
on a schedule, generates structured buy/sell/hold recommendations via the Claude API
(`claude-sonnet-5-5`), executes paper trades, logs signals and shadow-mode risk checks
to CSV files committed to GitHub, and renders performance in a self-contained HTML dashboard.

**GitHub repo:** `https://github.com/mfx-frid/eth-trader`  
**Live dashboard:** `https://mfx-frid.github.io/eth-trader/dashboard.html`  
**Owner:** Matiss Fridenbergs (Latvia, UTC+2 winter / UTC+3 summer)

---

## Coding principles (Karpathy Skills)

> Imported from [andrej-karpathy-skills/CLAUDE.md](https://github.com/forrestchang/andrej-karpathy-skills).
> Behavioral guidelines to reduce common LLM coding mistakes. These bias toward
> caution over speed. For trivial tasks, use judgement.

### 1. Think Before Coding
**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First
**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes
**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution
**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria enable independent looping. Weak criteria ("make it work")
require constant clarification.

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer
rewrites due to overcomplication, and clarifying questions come *before*
implementation rather than after mistakes.

---

## Repository structure

```
eth-trader/
├── coinbase_trader_v3.py      # ACTIVE — crypto trader (6 EUR pairs, JWT auth, ladder, hard stops + risk gate)
├── alpaca_trader_v2.py        # ACTIVE — stock trader (6 US tickers, trailing stops, ladder, Capitol Trades)
├── shadow.py                  # ACTIVE — Time Machine, 1% max-loss sizing, R:R >= 1 & 2% daily loss cap (gates BUYs)
├── crypto_portfolio.json      # ACTIVE — persistent crypto paper portfolio (clean €5,000 start on Dec 30, 2026)
├── coinbase_trade_log.csv     # ACTIVE — clean 26-column crypto signal + trade log (reset Dec 30, 2026)
├── alpaca_trade_log.csv       # ACTIVE — stock signal + trade log (576 rows as of Dec 29, 2026)
├── shadow_log.csv             # ACTIVE — risk-gate evaluation log (reset Dec 30, 2026)
├── archive/2026-experiment/   # ARCHIVE — April–Dec 2026 €1,000 experiment logs & portfolio (also git tag archive/2026-experiment)
├── dashboard.html             # ACTIVE — self-contained dashboard (data embedded as JS arrays)
├── backtest.py                # TOOL   — rule-based historical replay + MIN_CONFIDENCE grid sweep
├── archive_logs.py            # TOOL   — moves CSV rows older than N days into *_archive.csv
├── test_paper_buy.py          # TOOL   — one-off manual Alpaca paper buy test
├── tests/
│   ├── test_shadow.py         # TESTS  — 22 unit tests for shadow.py
│   └── test_trader.py         # TESTS  — 7 unit tests for hard stop-losses & risk-gated BUYs
├── .github/
│   └── workflows/
│       ├── trader.yml         # Crypto — every 2h at :17 UTC, 24/7 + workflow_dispatch
│       ├── trader_alpaca.yml  # Stocks — 4x/weekday inside US market hours + workflow_dispatch
│       └── test_paper_buy.yml # One-off manual dispatch test for Alpaca paper orders
├── CLAUDE.md                  # This file
└── TRANSFER_HANDOFF.md        # Migration / setup checklist for moving to a new environment
```

**Deprecated scripts (kept for history — do not use or reference):**
- `coinbase_trader_v2.py` — v2, single ticker only
- `alpaca_trader.py` — v1, had bracket order bug (422 error)

---

## Active scripts — key details

### `coinbase_trader_v3.py` — Crypto trader

**What it does:** Fetches live bid/ask + 50 daily candles from Coinbase Advanced Trade API,
calculates SMA-7, SMA-14, RSI-14, MACD (12/26/9), and VWAP-14, pulls news from Yahoo Finance,
sends to Claude API (`claude-sonnet-5-5`), runs shadow-mode checks (`shadow.py`), sweeps any
pending ladder rungs, simulates paper trades, saves state to `crypto_portfolio.json`, and
appends to `coinbase_trade_log.csv`. Fails with non-zero exit if all 6 tickers fail.

**Authentication:** Coinbase uses EC private key JWT (ES256, not HMAC). Critical imports:
```python
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.backends import default_backend
import jwt
```
Both `hashes` and `ec` must be imported even if not directly referenced — removing
them breaks JWT signing silently.

**Tickers tracked:**
```python
TICKERS = ["ETH-EUR", "BTC-EUR", "XRP-EUR", "SOL-EUR", "LTC-EUR", "DOGE-EUR"]
```

**Portfolio persistence:** Loads `crypto_portfolio.json` at start, saves at end.
Reset on Dec 30, 2026 to a clean **€5,000.00** paper balance (the April–Dec 2026 €1,000
experiment is preserved in `archive/2026-experiment/` and git tag `archive/2026-experiment`).
Never reset this file without explicit user instruction.

**Paper trading & risk rules (enforced in Python):**
- `MIN_CONFIDENCE = 7` — Claude must score ≥7/10 to trigger BUY
- Bullish MACD gate — BUY requires `macd_hist > 0`
- **Risk gate (`shadow.py`):** BUY requires `verdict == "PASS"` (Time Machine target-before-stop > stop-before-target, R:R ≥ 1.0, daily realized loss within 2% of equity)
- **Position sizing:** `min(eur_balance * 0.15 * confidence/10, size_new_eur)` where `size_new_eur` caps worst-case stop loss to 1% of equity
- **Hard stop-loss + trailing stop (`check_stop_losses`):** Runs at the start of every cycle before new orders. Stores entry stop (Claude's stop or `2 x ATR-14`) on the holding, ratchets a **5% trailing stop** upward once in profit (never lowers stop), and auto-sells + cancels pending ladder rungs if breached
- `LADDER_STEPS_PCT = [0.0, 2.0, 4.0]` — splits budget across 3 rungs (market, -2% limit, -4% limit stored in `pending_orders`)
- No duplicate positions — won't buy a coin already held

**Key environment variables (set in GitHub Secrets):**
- `COINBASE_API_KEY` — full `organizations/.../apiKeys/...` string
- `COINBASE_API_SECRET` — EC private key PEM block with real line breaks (not literal `\n`)
- `ANTHROPIC_API_KEY` — Claude API key

**CSV schema note:** Reset on Dec 30, 2026 with a clean 26-column v3 header (matching
`log_to_csv` exactly). Historical April–Dec 2026 rows in `archive/2026-experiment/` contain
mixed 25-column (v2) and 26-column (v3) rows.

---

### `alpaca_trader_v2.py` — Stock trader

**What it does:** Connects to Alpaca Paper Trading API, checks market hours via
`/v2/clock`, fetches 60-day price data & news from Yahoo Finance plus US politician
disclosures from Capitol Trades (`fetch_capitol_trades`), calculates SMA-7/14, RSI-14,
MACD, and VWAP-14, sends to Claude API (`claude-sonnet-5-5`), and places paper orders
on Alpaca (visible at app.alpaca.markets). Fails loudly if all 6 tickers fail.

**Authentication:** Simple key/secret headers:
```python
headers = {
    "APCA-API-KEY-ID": ALPACA_API_KEY,
    "APCA-API-SECRET-KEY": ALPACA_API_SECRET,
}
```

**Tickers tracked:**
```python
TICKERS = ["NVDA", "AAPL", "TSLA", "META", "AMD", "COIN"]
```

**Order execution & risk controls (hard-coded in Python, not just prompt):**
- Market orders + GTC trailing stop (`TRAIL_PERCENT = 3.0`, placed after `TRAIL_FILL_WAIT = 2`s) — **never** use bracket orders (they return HTTP 422 on Alpaca paper).
- 3-tranche ladder (`LADDER_STEPS_PCT = [0.0, 2.0, 4.0]`) — market buy for tranche 1, GTC limit buys at -2% and -4%.
- `MAX_POSITION_USD = 2000.0` — max $2,000 total across all 3 tranches
- `MAX_OPEN_TRADES = 4` — max 4 simultaneous positions
- `MIN_CONFIDENCE = 7` + bullish MACD gate (`macd_hist > 0`)
- Market hours guard — checks `is_market_open()` before placing any order

**Key environment variables (set in GitHub Secrets):**
- `ALPACA_API_KEY` — starts with `PK...`
- `ALPACA_API_SECRET` — plain string
- `ANTHROPIC_API_KEY` — shared with crypto script

**CSV schema note:** The header row in `alpaca_trade_log.csv` has 22 columns (v1 legacy),
while v2 appends 23 columns (inserts `market_open` right after `rsi_14`). Parsers must
branch on row length (22 vs 23) so `action` through `vwap_14` are not shifted by one column.

---

### `shadow.py` — Active risk gate & evaluation log (crypto)

Runs inside `coinbase_trader_v3.py` on every ticker, logs every evaluation to `shadow_log.csv`
(24 columns), and **actively gates and sizes new BUYs**:
1. **Time Machine:** 10,000 bootstrap simulations over the ticker's horizon drawn from the last 60 completed daily candles, plus historical replay on every past day with `macd_hist > 0`. Blocks if stop hits as often as target (`tm_target <= tm_stop`).
2. **Max-loss sizing:** Position size that loses at most `MAX_LOSS_PCT = 1%` of equity if the stop hits (combined with `MAX_POSITION` via `min(...)`).
3. **Risk checks:** `reward:risk >= 1.0` (`MIN_RR`) and today's realized P&L above `-2%` of equity (`MAX_DAILY_LOSS_PCT`).

Run all tests with: `py -m unittest discover -s tests -v` (29 tests).

---

### `crypto_portfolio.json` — Portfolio state

Persists between GitHub Actions runs via git commit alongside `coinbase_trade_log.csv` and
`shadow_log.csv`. Source of truth for the crypto paper portfolio. Never reset without explicit
user instruction.

---

### `dashboard.html` — Live dashboard

**Architecture:** Self-contained single HTML file with `CRYPTO_DATA`, `STOCK_DATA`, and
`PORTFOLIO` embedded directly as JS constants (no `fetch()` calls, avoiding GitHub Pages CORS
issues).

**Regeneration note:** Because `coinbase_trade_log.csv` (25 vs 26 cols) and `alpaca_trade_log.csv`
(22 vs 23 cols) contain mixed legacy/current row schemas, normalize rows by column length when
embedding into `dashboard.html` so `macd_hist`, `vwap_14`, `action`, and `portfolio_value` align
properly.

---

## GitHub Actions workflows

### `trader.yml` — Crypto (every 2 hours)
- Schedule: `cron: '17 */2 * * *'` + `workflow_dispatch` (ready for an external timer)
- Concurrency: `group: crypto-trader`, `cancel-in-progress: false`
- Runs: `python coinbase_trader_v3.py`
- Commits & pushes: `coinbase_trade_log.csv crypto_portfolio.json shadow_log.csv` (with `git pull --rebase` before push)

### `trader_alpaca.yml` — Stocks (4x/weekday, US market hours)
- Schedule: `cron: '45 14 * * 1-5'` and `cron: '30 16,18,20 * * 1-5'` + `workflow_dispatch`
- Concurrency: `group: stock-trader`, `cancel-in-progress: false`
- Runs: `python alpaca_trader_v2.py`
- Commits & pushes: `alpaca_trade_log.csv` (with `git pull --rebase` before push)

Both workflows set `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24: true` and `permissions: contents: write`.

---

## Claude API usage

**Model:** `claude-sonnet-5-5` (`claude-sonnet-4-20250514` was retired 2026-06-15).  
**Max tokens:** 600 per call  
**Cost:** ~$0.10–0.30/day (~90 API calls/day across crypto + stocks).  
**Output format:** Structured JSON (`action`, `confidence`, `price_target`, `stop_loss`, `reasoning`, `key_risks`, `time_horizon`).

---

## Hard rules — never violate these

1. **Never hardcode API keys in source files.** All keys go in GitHub Secrets or
   environment variables. Keys exposed in chat or code get auto-revoked by Anthropic.
2. **Never use bracket orders on Alpaca paper trading.** They return 422 errors.
   Use simple market orders + separate GTC trailing stop / limit orders.
3. **Never reset `crypto_portfolio.json` without user instruction.**
4. **Never add literal `\n` strings to the Coinbase private key.** The EC key must
   have real line breaks when stored as a GitHub Secret or env var.
5. **Always include both `hashes` and `ec` in cryptography imports** for Coinbase JWT signing.
6. **Dashboard data must be embedded, not fetched** (GitHub Pages CORS).
7. **Stock orders only fire during market hours** (`is_market_open()`).
8. **Handle mixed CSV row lengths** (25/26 crypto, 22/23 stocks) whenever parsing logs.

---

## Completed vs. remaining roadmap

**Implemented (Apr–Dec 2026):**
- Trailing stop orders (`TRAIL_PERCENT = 3.0`) on Alpaca
- 3-tranche ladder buy logic (`[0.0, 2.0, 4.0]`) on both crypto and stocks
- Capitol Trades politician disclosure feed on stocks
- MACD (with bullish histogram BUY gate) and VWAP-14 on both bots
- Rule-based backtest engine (`backtest.py`) with `--sweep`
- Log archiver (`archive_logs.py`)
- Shadow-mode Time Machine + max-loss sizing + R:R & daily loss cap (`shadow.py` + 22 unit tests)
- External timer readiness (`workflow_dispatch`, concurrency queue, `git pull --rebase`)

**Remaining / next steps:**
1. **External timer (optional):** Configure `cron-job.org` (or another scheduler) to POST to `workflow_dispatch` with a fine-grained GitHub PAT (`Actions: Read and write`), then remove GitHub's built-in `schedule:` triggers to avoid double runs.
2. **Review shadow-mode results & promote gates:** Evaluate `shadow_log.csv` (522 rows so far, all HOLD/BLOCK in bear/choppy conditions) before wiring shadow sizing/checks into live execution.
3. **Automate dashboard refresh:** Optionally regenerate `dashboard.html` on a schedule or workflow step so GitHub Pages stays current automatically.
4. **Alpaca MCP server / human approval step:** Still unimplemented if moving toward interactive control or real-money trading.

---

## Python dependencies

```
anthropic      # Claude API
yfinance       # Yahoo Finance — market data + news headlines
requests       # HTTP client for Coinbase + Alpaca APIs
cryptography   # EC key handling for Coinbase JWT
pyjwt          # JWT token generation for Coinbase auth
```

Install: `pip install anthropic yfinance requests cryptography pyjwt`

---

## Session startup checklist for Claude Code

1. Read this file first
2. Run `git pull --ff-only` (GitHub Actions commits new log rows frequently)
3. Check `crypto_portfolio.json` and latest rows of `coinbase_trade_log.csv`, `alpaca_trade_log.csv`, `shadow_log.csv`
4. Run unit tests: `py -m unittest discover -s tests -v`
5. Do not reset portfolio state or push workflow/parameter changes without user confirmation
