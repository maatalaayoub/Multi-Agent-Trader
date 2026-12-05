# Multi-Agent Trader: Experimental Testnet Demo

This repository is an experimental Python trading pipeline for Binance Spot
Testnet. It is intended for software experimentation, not for managing money.
Despite the repository name, it is not a group of collaborating LLM agents:
there is one LLM-backed technical analyst, alongside deterministic Python risk,
execution, and orchestration modules.

## What it contains

- **Market data** (`data/market_data.py`): fetches Binance OHLCV candles in
  sandbox mode, discards the forming candle, and calculates local indicators
  such as EMA, RSI, MACD, ATR, support, and resistance.
- **Technical analyst** (`agents/technical_analyst.py`): optionally sends the
  closed-candle snapshot to an OpenAI-compatible LLM endpoint and validates its
  structured response. It returns a conservative HOLD result when analysis
  cannot be completed.
- **Risk manager** (`agents/risk_manager.py`): checks confidence, volatility,
  level ordering, risk/reward, and position sizing in Python. It does not submit
  orders.
- **Execution module** (`agents/execution_agent.py`): validates approved
  sizing and supports dry runs. Its order path is restricted to Binance Spot
  Testnet and is additionally gated by explicit configuration.
- **Autopilot** (`autopilot.py`): runs repeated analysis cycles, applies
  token-saving checks and an hourly LLM-call cap, logs events, and generates
  periodic reports. It can submit Testnet orders only when all execution gates
  are enabled.
- **Dashboard** (`dashboard_app.py`): provides local market, analysis, risk,
  balance, dry-run, execution, and autopilot controls.

## Requirements and setup

Use Python 3.10 or newer. From PowerShell, run these commands from the project
root:

```powershell
if (-not (Test-Path .venv\Scripts\python.exe)) { python -m venv .venv }
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The `.env` copy command preserves an existing `.env`. Edit that local file to
configure your own Binance **Spot Testnet** credentials and, optionally, an
LLM API key and endpoint. Set a private random `DASHBOARD_API_TOKEN` there as
well. Never put credentials or the token in this README or commit them.
`.env` is listed in `.gitignore`.

**Review the copied template before using it:** the current `.env.example`
contains two `AUTOPILOT_ENABLED` entries with different values. Remove the
duplicate and keep one explicit value. For the default safe setup, use:

```dotenv
ALLOW_TESTNET_EXECUTION=False
AUTOPILOT_ENABLED=False
```

`config.py` also defaults both settings to `False` when they are not set. A
value in `.env` or the process environment can override those defaults.
`USE_TESTNET` is currently fixed to `True` in `config.py`.

You can activate the environment instead of using its Python path directly:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the dashboard

```powershell
.\.venv\Scripts\python.exe dashboard_app.py
```

Open <http://127.0.0.1:8000>. The dashboard binds to `127.0.0.1` by default.
The dashboard requires a bearer token for every `/api/*` route. Enter the
`DASHBOARD_API_TOKEN` value in the password field; it is held only in page
memory, sent in the Authorization header, and cleared when the page is closed
or locked. The token is not stored in browser storage, cookies, or URLs. If the
server token is missing or empty, API requests fail closed. Keep loopback
binding enabled as defense in depth; authentication does not make an
untrusted/public proxy or unencrypted tunnel safe.

The dashboard also rejects an ASGI HTTP server scope whose bind host is
non-loopback, and direct `python dashboard_app.py` startup fails before uvicorn
starts for a non-loopback host. A confirmed manual Testnet execution requires
both a request ID and the server-issued ID for the current approved analysis.
Each analysis run and request ID can be consumed only once in the dashboard
process; replays or stale analysis IDs are rejected with a conflict. These IDs
are duplicate protection, not a replacement for authentication.

Use **Run Analysis & Risk Check** for the market → analyst → risk pipeline, or
**Dry Run Order** to validate sizing without submitting an order. Dashboard
order submission requires the Testnet execution opt-in and explicit
confirmation.

## Manual analysis and integration checks

Use the dashboard's **Run Analysis & Risk Check** control for a manual market
data → technical analyst → risk manager run. Unit-test files named
`test_market_data.py`, `test_technical_agent.py`, and `test_risk_agent.py` use
local fixtures and mocks; running them does not fetch candles or call an LLM.

`test_connection.py` is a separate, manually invoked integration check. Running
it loads `.env` and contacts Binance Spot Testnet to fetch the configured
account balance:

```powershell
.\.venv\Scripts\python.exe test_connection.py
```

It is not executed by the unit-test command below. The
`test_execution_agent.py --live-testnet` option is also outside the unit suite
and can submit a Testnet order when execution is explicitly enabled; do not use
that option for routine tests.

## Autopilot

The continuous worker can be started from the dashboard's **Start Autopilot**
button or from PowerShell:

```powershell
.\.venv\Scripts\python.exe autopilot.py
```

Continuous mode requires `AUTOPILOT_ENABLED=True`; otherwise the worker exits
without running cycles. One cycle can be requested with:

```powershell
.\.venv\Scripts\python.exe autopilot.py --once
```

**Important:** `--once` is not an order-free mode. If `AUTOPILOT_ENABLED=True`,
`ALLOW_TESTNET_EXECUTION=True`, and risk checks approve a signal, that cycle can
submit a Testnet order. Keep `ALLOW_TESTNET_EXECUTION=False` for analysis-only
autopilot use. When execution is enabled, the dashboard asks for confirmation
when starting its worker; orders may then be submitted automatically until the
worker is stopped.

The worker checks for new candles or material market movement before calling
the LLM, enforces `MAX_LLM_CALLS_PER_HOUR`, and writes persistent events and
reports under `logs/`. The dashboard's **Stop Autopilot** button stops the
dashboard-managed worker; closing the browser does not stop that worker.

## Offline historical OHLCV files

`backtest.data.load_ohlcv_csv()` reads a local CSV only; it has no exchange,
HTTP, or LLM integration. Each file represents one symbol and timeframe and
must include these columns:

```csv
symbol,timeframe,timestamp,open,high,low,close,volume
BTC/USDT,1h,2025-01-01T00:00:00Z,100,105,98,102,10
BTC/USDT,1h,2025-01-01T01:00:00Z,102,107,101,106,12
```

`timestamp` is the candle open time and must include a timezone (`Z` or an
explicit UTC offset); the loader normalizes it to UTC. A file must contain one
symbol and one fixed-duration timeframe (`m`, `h`, `d`, or `w`), with rows
already strictly ordered and unique. Prices, volume, and OHLC relationships
are validated. Missing expected intervals are rejected by default. Passing
`allow_gaps=True` returns the missing intervals as metadata; it never creates
or interpolates candles. This is only an input loader, not a backtest engine,
strategy, or performance evaluation.

`backtest.replay_market_snapshots()` consumes a validated `HistoricalOHLCV`
object and emits one snapshot per row. CSV `timestamp` is the candle **open**
time; replay's `decision_timestamp` and `last_closed_timestamp` are the UTC
candle **close** boundary. Each historical row is treated as complete at that
boundary, so replay does not drop the final row as the live-fetch path does.
Indicators use only the prefix through the current closed candle and the same
`ta` EMA, RSI, MACD, ATR, and 30-candle support/resistance formulas as the live
path. Snapshots remain `ready=False` with unavailable indicators set to `null`
until all indicator values exist. Replay rejects invalid or gapped input,
including data loaded with `allow_gaps=True`; it does not fill gaps or generate
signals, orders, or performance results.

### Downloading public Binance Spot candles

`python -m backtest.download_data` is a separate, explicit downloader for
public Binance Spot klines. It uses only the unauthenticated
`https://api.binance.com/api/v3/klines` market-data endpoint; it does not load
`.env`, use CCXT, or access balances or orders. The defaults are `BTC/USDT`,
`1h`, and the trailing two calendar years through the current UTC time. It
prints the resolved UTC range. Start is inclusive and end is exclusive:

```powershell
.\.venv\Scripts\python.exe -m backtest.download_data `
  --output .\data\btc-usdt-1h.csv
```

Use `--start 2024-01-01T00:00:00Z --end 2026-01-01T00:00:00Z` to specify a
different UTC range. The downloader pages at Binance's public kline limit,
uses bounded retries, excludes candles not fully closed at retrieval time,
and validates the resulting CSV with `load_ohlcv_csv()`. Gaps, duplicates,
malformed responses, and empty results fail rather than being filled. Existing
CSV or manifest files are refused unless `--overwrite` is explicitly supplied.
A sibling `<output>.manifest.json` records the source, symbol, timeframe, UTC
range, retrieval time, row count, schema version, and SHA-256 checksum.

Public historical candles do not contain historical spread, order-book depth,
latency, or realistic fill information. They are inputs for an approximate
offline simulation, not evidence of executable prices or future performance.

`backtest.decisions.TimestampedDecisionProvider` accepts locally supplied
decision records for replay. Each record requires `symbol`, `timeframe`,
`decision_timestamp` (an ISO-8601 timestamp with an explicit timezone, matching
the replay snapshot's close boundary), and `signal` (`BUY`, `SELL`, or `HOLD`).
Optional `confidence` must be an integer from 0 to 100. Optional `risk_levels`
must contain positive finite `suggested_entry`,
`stop_loss`, and `take_profit` values for BUY/SELL, with directionally ordered
levels; HOLD requires all three values to be null. Decisions are matched only
to the snapshot with the exact UTC `decision_timestamp`. Missing timestamps
return HOLD; malformed or mismatched records raise a validation error. This
provider uses only supplied local records: it never calls the LLM or network
and does not implement a strategy, order simulation, or portfolio accounting.

## Offline simulated Spot broker

`backtest.simulator.SimulatedSpotBroker` runs a deterministic cash-only
simulation over one validated local symbol series and a
`TimestampedDecisionProvider`.
Create a `SpotSimulationConfig` with explicit `initial_capital` and
`quote_order_size`; no account state is read from the exchange. This module is
isolated from production execution and has no network or live-order path.
Initial capital must be greater than zero and at most 1e12 quote units;
`quote_order_size` must be positive and no greater than initial capital.
Configuration validation also limits taker fees to 0-10%, spread and slippage
to 0-1000 bps each, and participation to greater than zero through 100%.
The result includes the applied cost and participation assumptions.

The simulator processes each provider result at that replay snapshot's exact
UTC close timestamp. A BUY or SELL decision is queued and can fill no earlier
than the next candle open; a signal on the final candle remains unexecuted
because there is no following open. Participation for all fills during a
candle—including signal and protective fills—is capped using only the
preceding completed candle's reported base volume as a pre-open estimate. The
first candle has no such estimate, so its fill cap is zero. This avoids using
the current candle's eventual volume to justify an open fill. It is an estimate,
not a guarantee of actual participation: current-candle volume may be lower or
higher. BUY spends the configured quote notional and SELL attempts to liquidate
all existing base inventory. Shorting, leverage,
and adding to an already-open position are not supported. SELL risk levels are
validated but explicitly marked as ignored because SELL only closes Spot
inventory; BUY stop-loss and take-profit levels protect the opened long.
The BUY `suggested_entry` is validated but does not set the fill price; the
next open is used. If a BUY omits risk levels, it has no protective exit.

Default cost assumptions are a 0.1% taker fee on each fill, 10 bps full spread
(half applied adversely on each side), and 5 bps adverse slippage per fill.
The default maximum participation is 10% of the preceding completed candle's
reported base volume, shared across fills in the next candle. If a signal order
exceeds this estimated cap, the available portion fills and the remainder is
canceled. A partially filled protective exit remains pending for later candles. A BUY that cannot
cover the actual fill plus its fee is rejected rather than resized. Fees are
deducted from quote cash; realized P&L includes allocated entry costs and exit
fees. Unrealized P&L is the close mark minus remaining cost basis (including
entry fees) and does not subtract hypothetical future exit costs. Marked equity
is quote cash plus the final candle-close value of base inventory. Each run
uses one symbol series; balances and positions are isolated to that run. Open
positions are not forcibly liquidated at the end; any remaining inventory is
reported and marked at the final close.

Stops and targets are evaluated only after entry, against subsequent candle
opens and ranges. If a candle touches both stop and target, the stop is applied.
A stop gap fills from the worse opening price; a target gap is conservatively
filled at the target, with no assumed price improvement. When an intrabar
trigger is known only from OHLC, its exact intrabar time and price path are
unknown; the simulator labels it as an intrabar-range fill and does not infer a
path. Volume limits also apply to protective exits.

These are explicit simulation assumptions, not exchange fill guarantees. The
simulator does not reproduce an order book, changing liquidity, latency,
precision rules, or all real market mechanics. Its decisions must be supplied
locally; it does not call or represent the current LLM analyst and does not
select or tune a strategy. This is not a profitability assessment.

## Offline performance reports

`backtest.metrics.build_performance_report(simulation_result, historical_data)`
consumes the simulator output and the same local `HistoricalOHLCV` series.
It validates that close marks, timestamps, fees, and data period align. The
report includes the data range, symbol/timeframe, capital, simulator cost and
fill-timing assumptions, ending inventory, net return, gross return before fees,
drawdown,
annualized volatility, turnover, exposure, completed-trade statistics, and
fee totals. It does not change or rerun the simulation.

Returns use the initial capital followed by each candle-close equity sample.
Volatility is the sample standard deviation of simple per-candle returns,
annualized using 365.2425 days per year for a continuous 24/7 market. Sharpe
uses a zero risk-free rate; Sortino uses a zero per-period target and downside
deviation computed across all periods, treating positive returns as zero
downside. Maximum drawdown is a negative percentage; its duration runs from
the preceding peak through recovery, or to the final sample if not recovered.
Both ratios and annualized volatility are unavailable when there are fewer
than two return observations; zero volatility/downside deviation also makes
the corresponding ratio unavailable. Reasons are included rather than
substituting misleading values. Final cumulative equity-curve fees must match
both result-level and fill-event fee totals within a relative tolerance of
`1e-9` and an absolute tolerance of `1e-8` quote units.

Gross return before fees adds paid fees back to ending equity; modeled spread
and slippage remain included. Turnover is filled buy plus sell quote notional
divided by starting capital. Exposure is close-marked base inventory divided
by close-marked equity. Trade count and win/loss statistics include only
completed long round trips reconstructed from simulator fill events; remaining
open positions are excluded from those statistics. Average loss is negative.
Profit factor is unavailable when there are no losing completed trades.

Two explicitly labeled baselines use the same local range and cost
assumptions. The no-trade baseline holds starting cash. The buy-and-hold Spot
baseline remains in cash for the first candle, then invests available starting
cash net of its entry fee at the second candle open (the first open with a
completed prior candle available). It applies the same spread/slippage and
participation estimate from that preceding candle's volume; with fewer than
two candles it remains in cash. It marks remaining inventory at the final
close. It is a reference baseline, not a strategy result. Neither baseline
forcibly liquidates inventory at the end.
Reports can be rendered with
`backtest.metrics.render_performance_report_markdown()` or written to
caller-selected local paths with
`backtest.metrics.write_performance_report()`; no generation timestamp is
added, so identical inputs produce identical output.

## Offline command-line runner

`python -m backtest.run` connects the local CSV loader, causal replay,
timestamped decision provider, simulated Spot broker, and metrics report. It
imports no exchange, HTTP, LLM, dashboard, autopilot, or production-execution
modules. The default workflow uses user-supplied decisions and does not
represent the current LLM analyst.

The candle input uses the OHLCV CSV schema above. Decision JSON must be a
top-level array of decision records with the same fields and validation rules
described for `TimestampedDecisionProvider`. Timestamps must be UTC candle
close times present in the candle file. CSV decisions use columns
`symbol,timeframe,decision_timestamp,signal`; optional `confidence` and
`risk_levels` columns are accepted, with `risk_levels` containing a JSON
object. Missing decision timestamps are passed to the provider and fail closed
as HOLD; extra timestamps that do not match a candle close are rejected.

Example invocation (use local synthetic files, never credentials or live
market inputs):

```powershell
.\.venv\Scripts\python.exe -m backtest.run `
  --candles .\synthetic-candles.csv `
  --decisions .\synthetic-decisions.json `
  --initial-capital 1000 `
  --quote-order-size 100 `
  --output .\synthetic-report.json
```

As an explicitly separate benchmark mode, `--baseline deterministic-technical`
generates fixed decisions locally and is mutually exclusive with
`--decisions`. It requires no decision file:

```powershell
.\.venv\Scripts\python.exe -m backtest.run `
  --candles .\synthetic-candles.csv `
  --baseline deterministic-technical `
  --initial-capital 1000 `
  --quote-order-size 100 `
  --output .\synthetic-baseline-report.json
```

The deterministic technical benchmark is deliberately simple and fixed in
`backtest/baselines.py`; its parameters are recorded in both report formats
and are not optimized. It is evaluated online by the simulator at each
completed candle close; it does not precompute decisions or inspect future
candles. After warm-up, it BUYs only when `EMA_20` crosses above `EMA_50` and
the broker reports zero base inventory. It SELLs when `EMA_20` crosses below
`EMA_50` while the broker reports positive inventory. If a SELL only partially
fills, the provider continues returning SELL at later closes while inventory
remains, until a protective exit takes precedence or the broker becomes flat.
A BUY uses the current completed snapshot's close as `suggested_entry`, with
`stop_loss` two `ATR_14` below and `take_profit` four `ATR_14` above;
invalid/non-positive levels fail closed to HOLD. Warm-up, missing, or invalid
required values also produce HOLD.

The simulator passes the provider a read-only state containing actual
inventory and any pending protective exit, after processing that bar's
fills/protection. While a protective exit is pending, the baseline returns
HOLD and submits no competing signal. If a protective exit fully closes a
position during a bar, the baseline defers entry evaluation until the next
close decision. The simulator remains authoritative and does not permit
shorting. Reports distinguish provider decision events from actual filled,
partial, rejected, and ignored events; generated signals are not treated as
fills.

This is a deterministic offline benchmark, **not the current LLM analyst or
strategy**, and not a profitability assessment or recommendation for
real-money trading. It does not tune its fixed parameters against results.

The runner writes JSON to the `--output` path and Markdown beside it with the
same basename. Existing reports are refused by default; `--overwrite` is
required to replace report outputs and never permits overwriting either input.
`--validate-only` validates candles, decision timestamps/schema or generated
baseline decisions, and simulation configuration without running the broker
or writing reports. The reports identify input basenames, decision
coverage/provenance, assumptions, ending open positions, and explicitly label
the benchmark as separate from the current LLM analyst. They do not establish
future profitability. This is an offline approximate simulation, not
real-money readiness.

### Chronological baseline holdout evaluation

For a chronological out-of-sample evaluation of the fixed deterministic
benchmark, pass both `--evaluation-start` and `--evaluation-end` with explicit
UTC candle-close timestamps. These options are available only with
`--baseline deterministic-technical`; the boundaries must exactly match
available replay close timestamps and be in chronological order. At least two
evaluation candles are required, and the immediately preceding candle must
have ready indicators. Invalid, too-short, or insufficiently warmed ranges fail
instead of being shifted automatically.

Candles before the inclusive evaluation start are used only to warm indicators
and seed the previous close needed to evaluate a crossover at the boundary.
The simulator makes no baseline decisions or trades before that boundary and
stops at the inclusive evaluation end. Only evaluation candles, decisions,
fills, and equity marks are reported/scored. Earlier warm-up rows and the exact
evaluation range are shown separately in both report formats. Rows remain
strictly chronological; no shuffling occurs. Baseline rules, risk levels, and
simulation cost/liquidity parameters are unchanged. This evaluates only the
fixed deterministic benchmark, not the current LLM analyst; a chronological
holdout is not proof of future profitability.

For example, the following command describes a six-month holdout ending at
the latest fully closed candle in the currently downloaded local dataset. It
is an example only and has not been run:

```powershell
.\.venv\Scripts\python.exe -m backtest.run `
  --candles .\data\btc-usdt-1h.csv `
  --baseline deterministic-technical `
  --initial-capital 1000 `
  --quote-order-size 50 `
  --evaluation-start 2026-06-01T15:00:00Z `
  --evaluation-end 2026-12-01T15:00:00Z `
  --output .\reports\btc-1h-holdout-2026-06-01_2026-12-01\holdout.json
```

These are deterministic summaries of approximate OHLCV fills, not exchange
execution guarantees. OHLCV cannot reveal intrabar price paths or order-book
liquidity. Metrics and baselines do not establish future profitability or
real-money suitability.

## Tests

Run the complete offline unit-test suite with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

The tests isolate configuration from local `.env` values and use mocked
exchange, HTTP, LLM, process, clock, and filesystem behavior. They make no
external network requests and submit no orders. `test_connection.py` has a
manual integration entry point; unittest discovery imports the module but does
not invoke that entry point.

## Safety and limitations

- Execution is restricted to Binance Spot Testnet; `ALLOW_TESTNET_EXECUTION`
  defaults to `False`. Autopilot also defaults to `False` and requires
  `USE_TESTNET=True`.
- The risk manager caps risk per trade at 1.0%, even if
  `RISK_PER_TRADE_PCT` is configured higher. The execution agent independently
  caps each requested quote-sized market order at 50 USDT and fails closed if
  the exchange does not confirm quote-sized market-order support. A market
  order's actual fill cost and fees may differ; 50 USDT is not a guarantee of
  final total spend. Live execution also rejects snapshots older than one
  timeframe beyond candle close or tickers more than 15 seconds old.
- Testnet behavior does not establish how a strategy would perform with real
  funds. Backtesting and profitability have not been established.
- This is experimental software, not a production-ready trading system or
  financial advice. It is not approved for real-money trading.
