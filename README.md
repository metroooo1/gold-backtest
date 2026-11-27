# gold-backtest

A Python harness that tests three intraday XAUUSD rule sets and asks one
question: **how often would each one pass an Iceberg 1-Step Unlimited $5,000
evaluation** (+10% target, 3% daily drawdown, 6% total drawdown)?

> Status: built and unit-tested on synthetic data only. No conclusion about
> any strategy has been drawn yet: that needs real Dukascopy data (below).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

### 1. Get the data

Dukascopy's free 1-minute XAUUSD history, as CSV. Either:

- **dukascopy-node** (no account needed). Run `npx dukascopy-node --help` first in
  case a flag has changed:
  ```bash
  npx dukascopy-node -i xauusd -from 2019-01-01 -to 2026-11-01 -t m1 -f csv -v
  ```
  Then move the file from `./download/` to `data/xauusd_m1.csv`.
- **Dukascopy website export** ("Historical data feed", 1 minute, BID, GMT).
  Both the `Gmt time` and the `Local time … GMT+0200` formats are read.

The loader also takes any CSV with a time column plus open/high/low/close/volume.
`goldbt/data.py` has a `BarSource` interface, so a Hyperliquid loader can be added later.

### 2. Check the building blocks by eye (do this first)

```bash
python -m goldbt verify --data data/xauusd_m1.csv --n 8
# or pick sessions: --dates 2024-03-08,2024-06-12
```

Each PNG in `results/verify/` shows:

- **Top:** 4h candles, confirmed swings, the anchored volume profile (POC and
  value area) and the proven levels active at that moment.
- **Bottom:** the session's 5m candles, the noise band, VWAP, level touches
  numbered by retest, and A/B signals with their stops.

If a swing or level looks wrong here, every later number is wrong too.

### 3. Run the backtest

```bash
python -m goldbt run --data data/xauusd_m1.csv --config config.toml
python -m goldbt run --data data/xauusd_m1.csv --strategies A --set strategy_a.min_rr=3
```

Writes the following to `results/`:

- **`summary.md` / `summary.json`:** per strategy, in-sample and
  out-of-sample. Trades, win rate, average win and loss in R, expectancy,
  profit factor, max drawdown and longest losing streak. Then the rolling
  evaluation: pass rate, fail rate (and whether daily or total drawdown
  caused it), the share still open at the end of the data, and median days
  to pass.
- **`trades_<S>.csv`:** the trade log, for manual review.
- **`eval_attempts_<S>.csv`:** one row per simulated $5,000 attempt.
- **`equity_curve.png`:** closed-trade equity for each strategy, with the
  out-of-sample split marked.

By default the last 30% of the history is held out (`eval.oos_fraction`).
Tune on in-sample, and look at out-of-sample last.

All parameters live in `goldbt/config.py` and `config.example.toml`. Copy it
to `config.toml`, or use `--set section.key=value`.

## What the code does

| Piece | Implementation |
|---|---|
| Swings (4h) | High with 3 strictly lower highs on each side (mirror for lows); known only after the 3rd bar to the right closes |
| Trend | Last two swing highs **and** last two swing lows both rising (up) or both falling (down) |
| Volume profile | 5m volume spread evenly over each bar's range, $0.50 bins; uptrend anchor = latest swing high and the swing low before it (mirrored for downtrends); POC plus 70% value area grown from the POC |
| Proven level | Local low (high) on the level timeframe from which price moved ≥ 1.5 × ATR(14) away within 5 bars; valid for retests 1 and 2 only; a new level within 0.25 ATR of an active one is dropped |
| Noise band | Zarattini, Aziz & Barbon (2024): the mean absolute move from the session open at the same time of day over the previous 14 sessions; upper edge uses max(open, previous close), lower edge uses min |
| A | Trend + proven level in [VAL, POC] (longs) + 5m wick through the level and close back + inside the band → next open; stop beyond the wick + 0.1 ATR; target = last swing; skip if < 2R |
| B | After a 5m close outside the band, a rejection at the band edge or at a proven level within 1 ATR beyond it → next open; exit at the next open after a close back through the tighter of VWAP and the band edge; flat at session end |
| C | A only until the session's first close outside the band, B only after it |
| Risk | 0.5% of the starting balance per trade, sized from the stop distance; one position at a time; no new trades after 2 losses in a trading day |
| Costs | Data is BID: longs pay the spread on entry, shorts on exit; slippage on market entries and stop exits; optional commission |
| Evaluation | A fresh $5,000 attempt every 7 days. Equity is checked on every bar with the bar's worst price. Fail at 3% below the day's starting balance or 6% below the initial balance; pass at +10%. A bar that could do both counts as a fail |

## Interpretations and deviations: please check these

Where the spec is silent or ambiguous, the choices below were made. Each one
is a config key.

1. **Proven-level timeframe** = 1h (`data.level_tf`). The spec doesn't say.
   On 5m there are hundreds of levels; on 4h there are very few.
2. **"Price above the POC" for A.** Read as: the last 4h close is above the
   VAL (`strategy_a.require_4h_close`), and the touched level lies between
   the VAL and the POC (`strategy_a.zone`). Taken literally (price above the
   POC while pulling back below it), the rule contradicts itself.
3. **Noise-band warm-up of 30 minutes** (`band.warmup_minutes`): **a
   deviation from the spec.** Right at the open the band is only cents wide,
   so on test data about 96% of sessions closed outside it within 10 minutes.
   That made C identical to B. The paper also first checks 30 minutes after
   the open. Set it to 0 to follow the spec literally.
4. **Session** = 08:30–16:00 New York (`session.*`). This is the COMEX gold
   open. Change it if you meant the 09:30 equity open.
5. **B trailing exit** follows the paper: exit at the next open after a 5m
   close beyond the trail line. `strategy_b.trail_on_close = false` uses an
   intrabar ratcheting stop instead.
6. **A trades are not flattened at session end.** The spec only says that
   for B. Every open trade is closed before a weekend or holiday gap.
7. **Prop rules** (`prop.*`). The daily limit is 3% of the *initial* balance,
   measured from the balance at the 17:00 New York reset. The total drawdown
   floor is static, at $4,700. **Check these against Iceberg's current rule
   text.** Firms differ on day-start equity versus balance, and on static
   versus trailing drawdown, and each of those is a switch here.
8. **Same-bar ambiguity is resolved pessimistically.** Stop before target,
   and breach before pass. This understates results slightly.

## Likely weak spots to test

- **A's reward to risk is extreme.** The stop sits behind one 5m wick, while
  the target is a 4h swing. On test data, accepted setups ranged from 2R to
  over 100R, which means a very low win rate and long losing streaks. Try
  `strategy_a.target_cap_r` (for example 3–5) or a wider `stop_buffer_atr`.
- **The two-losses-a-day stop** interacts with B, which can lose twice in
  quick succession around a false breakout.
- **Dukascopy volume is tick volume, not traded volume.** The profile's POC
  is an approximation.

## Layout

```
goldbt/
  config.py       all parameters (dataclasses, TOML and --set overrides)
  data.py         CSV loader (Dukascopy formats), resampling, news calendar
  features.py     ATR, swings, trend, volume profile, proven levels, noise band, VWAP
  strategies.py   signal generation for A, B, C
  execution.py    fills, costs, exits, daily loss stop, per-bar P&L paths
  evaluation.py   prop-firm rules and the rolling evaluation simulation
  metrics.py      trade statistics
  report.py       CSVs, summary, equity chart
  verify.py       building-block charts
  synthetic.py    synthetic test data (tests only; never for conclusions)
tests/            no-look-ahead check, definitions, fills, prop rules, loader
```
