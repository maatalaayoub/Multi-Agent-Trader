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

## Manual analysis and checks

These scripts run the corresponding part of the project:

```powershell
.\.venv\Scripts\python.exe test_connection.py
.\.venv\Scripts\python.exe test_market_data.py
.\.venv\Scripts\python.exe test_technical_agent.py
.\.venv\Scripts\python.exe test_risk_agent.py
```

These are integration-style scripts and may contact external services:
`test_connection.py` uses configured credentials to fetch a Binance Spot
Testnet balance; the market-data and technical/risk scripts fetch Binance
market data, and the technical/risk scripts can call the configured LLM.
`test_risk_agent.py` uses a fixed sample quote balance of `1000.0` for its
analysis risk evaluation. None of these scripts intentionally submits orders.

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

## Tests

Run the focused offline safety and autopilot tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_dashboard_autopilot test_autopilot test_execution_agent
```

These unit tests mock process creation and exchange access. They do not contact
Binance or submit orders. Do not pass `--live-testnet` to
`test_execution_agent.py` unless intentionally testing an order on Spot
Testnet; that option can submit one.

## Safety and limitations

- Execution is restricted to Binance Spot Testnet; `ALLOW_TESTNET_EXECUTION`
  defaults to `False`. Autopilot also defaults to `False` and requires
  `USE_TESTNET=True`.
- Testnet behavior does not establish how a strategy would perform with real
  funds. Backtesting and profitability have not been established.
- This is experimental software, not a production-ready trading system or
  financial advice. It is not approved for real-money trading.
