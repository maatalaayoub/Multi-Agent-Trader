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
LLM API key and endpoint. Never put credentials in this README or commit them.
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
**It has no authentication. Do not bind it to `0.0.0.0`, expose it to a
network, or put it behind a public proxy.**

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
- Testnet behavior does not establish how a strategy would perform with real
  funds. Backtesting and profitability have not been established.
- This is experimental software, not a production-ready trading system or
  financial advice. It is not approved for real-money trading.
