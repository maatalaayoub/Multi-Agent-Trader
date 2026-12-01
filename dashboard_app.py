"""Loopback-only FastAPI dashboard for the demo trading pipeline."""

import math
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import ccxt
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import autopilot as autopilot_service
from agents.risk_manager import evaluate_risk
from agents.technical_analyst import analyze_market
from config import (
    ALLOW_TESTNET_EXECUTION,
    AUTOPILOT_ENABLED,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    EXCHANGE_API_KEY,
    EXCHANGE_SECRET_KEY,
    USE_TESTNET,
)
from data.market_data import MarketDataError, get_market_snapshot

try:
    from agents.execution_agent import execute_demo_order
except ImportError:
    execute_demo_order = None


ALLOWED_SYMBOLS = ("BTC/USDT", "ETH/USDT", "BNB/USDT")
ALLOWED_TIMEFRAMES = ("15m", "1h", "4h", "1d")
COMMON_ASSETS = ("USDT", "BTC", "ETH", "BNB")
STATE_LOCK = threading.Lock()
LATEST_RUN: dict[str, Any] | None = None
RECENT_LOGS: list[dict[str, str]] = []
MAX_LOG_ENTRIES = 50

app = FastAPI(
    title="Multi-Agent Demo Trading Dashboard",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


class AnalysisRequest(BaseModel):
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME


class ExecutionRequest(BaseModel):
    dry_run: bool = True
    confirm: bool = False


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML


@app.get("/api/config")
def dashboard_config() -> dict[str, Any]:
    return {
        "use_testnet": USE_TESTNET,
        "allow_testnet_execution": ALLOW_TESTNET_EXECUTION,
        "autopilot_enabled": AUTOPILOT_ENABLED,
        "execution_available": execute_demo_order is not None,
    }


@app.get("/api/state")
def dashboard_state() -> dict[str, Any]:
    with STATE_LOCK:
        return {
            "latest_run": LATEST_RUN,
            "recent_logs": list(reversed(RECENT_LOGS)),
        }


@app.get("/api/autopilot")
def autopilot_state() -> dict[str, Any]:
    return {
        "status": autopilot_service.get_autopilot_status(),
        "recent_events": autopilot_service.read_recent_events(limit=20),
        "latest_report": autopilot_service.read_latest_report(),
    }


@app.post("/api/autopilot/report")
def generate_autopilot_report() -> dict[str, Any]:
    try:
        return autopilot_service.build_periodic_report(hours=24)
    except (autopilot_service.EventLogError, ValueError):
        raise HTTPException(
            status_code=502, detail="Could not generate the autopilot report."
        ) from None


@app.get("/api/balances")
def demo_balances() -> dict[str, Any]:
    empty_assets = [
        {"asset": asset, "free": 0.0, "total": 0.0} for asset in COMMON_ASSETS
    ]
    if not USE_TESTNET:
        return {
            "available": False,
            "testnet": False,
            "assets": empty_assets,
            "message": "Balance display is restricted to Binance Spot Testnet.",
        }
    if not EXCHANGE_API_KEY or not EXCHANGE_SECRET_KEY:
        return {
            "available": False,
            "testnet": True,
            "assets": empty_assets,
            "message": "Binance Testnet API credentials are not configured.",
        }

    try:
        exchange = ccxt.binance(
            {
                "apiKey": EXCHANGE_API_KEY,
                "secret": EXCHANGE_SECRET_KEY,
                "enableRateLimit": True,
            }
        )
        exchange.set_sandbox_mode(True)
        balance = exchange.fetch_balance()
    except ccxt.BaseError as error:
        return {
            "available": False,
            "testnet": True,
            "assets": empty_assets,
            "message": f"Testnet balance lookup failed ({type(error).__name__}).",
        }

    if not isinstance(balance, Mapping):
        return {
            "available": False,
            "testnet": True,
            "assets": empty_assets,
            "message": "Testnet balance response was invalid.",
        }
    free_balances = balance.get("free") or {}
    total_balances = balance.get("total") or {}
    if not isinstance(free_balances, Mapping):
        free_balances = {}
    if not isinstance(total_balances, Mapping):
        total_balances = {}
    assets = set(COMMON_ASSETS)
    assets.update(
        name
        for name, value in total_balances.items()
        if _amount(value) > 0
    )
    assets.update(
        name
        for name, value in free_balances.items()
        if _amount(value) > 0
    )
    summary = [
        {
            "asset": asset,
            "free": _amount(free_balances.get(asset)),
            "total": _amount(total_balances.get(asset)),
        }
        for asset in sorted(assets, key=_asset_sort_key)
    ]
    return {
        "available": True,
        "testnet": True,
        "assets": summary,
        "message": "Connected to Binance Spot Testnet.",
    }


@app.post("/api/analyze")
def run_analysis(request: AnalysisRequest) -> dict[str, Any]:
    if request.symbol not in ALLOWED_SYMBOLS:
        raise HTTPException(status_code=422, detail="Select a supported symbol.")
    if request.timeframe not in ALLOWED_TIMEFRAMES:
        raise HTTPException(status_code=422, detail="Select a supported timeframe.")

    try:
        snapshot = get_market_snapshot(
            symbol=request.symbol, timeframe=request.timeframe
        )
    except (MarketDataError, ValueError):
        raise HTTPException(
            status_code=502, detail="Could not fetch the requested market snapshot."
        ) from None

    technical_analysis = analyze_market(snapshot)
    risk_decision = evaluate_risk(technical_analysis, market_snapshot=snapshot)
    latest = {
        "market_snapshot": snapshot,
        "technical_analysis": technical_analysis,
        "risk_decision": risk_decision,
    }
    with STATE_LOCK:
        global LATEST_RUN
        LATEST_RUN = latest
    _append_log(
        "Analysis & risk check",
        risk_decision.get("decision", "UNKNOWN"),
        risk_decision.get("reasons", []),
    )
    return latest


@app.post("/api/dry-run")
def dry_run_order() -> dict[str, Any]:
    return _run_execution(dry_run=True, confirm=False)


@app.post("/api/execute")
def execute_order(request: ExecutionRequest) -> dict[str, Any]:
    return _run_execution(dry_run=request.dry_run, confirm=request.confirm)


def _run_execution(dry_run: bool, confirm: bool) -> dict[str, Any]:
    if execute_demo_order is None:
        raise HTTPException(
            status_code=503, detail="The execution agent is unavailable."
        )
    with STATE_LOCK:
        latest = LATEST_RUN
    if latest is None:
        raise HTTPException(
            status_code=409, detail="Run analysis before requesting an order."
        )

    if not dry_run:
        if not USE_TESTNET:
            raise HTTPException(
                status_code=403, detail="Execution is restricted to Binance Testnet."
            )
        if not ALLOW_TESTNET_EXECUTION:
            raise HTTPException(
                status_code=403,
                detail="Testnet execution is disabled in configuration.",
            )
        if not confirm:
            raise HTTPException(
                status_code=400, detail="Explicit order confirmation is required."
            )

    result = execute_demo_order(
        latest["risk_decision"],
        market_snapshot=latest["market_snapshot"],
        dry_run=dry_run,
    )
    action = "Dry-run order" if dry_run else "Testnet order"
    details = list(result.get("reasons", []))
    if result.get("order_id") is not None:
        details.append(f"Order ID: {result['order_id']}")
    if result.get("amount") is not None:
        details.append(f"Amount: {result['amount']}")
    if result.get("estimated_cost") is not None:
        details.append(f"Estimated cost: {result['estimated_cost']}")
    _append_log(action, result.get("status", "UNKNOWN"), details)
    return result


def _append_log(action: str, status: str, reasons: Any) -> None:
    safe_reasons = reasons if isinstance(reasons, list) else []
    message = " ".join(str(reason) for reason in safe_reasons)
    entry = {
        "time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "action": action,
        "status": str(status),
        "message": message[:240],
    }
    with STATE_LOCK:
        RECENT_LOGS.append(entry)
        if len(RECENT_LOGS) > MAX_LOG_ENTRIES:
            del RECENT_LOGS[:-MAX_LOG_ENTRIES]


def _amount(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        amount = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return round(amount, 8) if math.isfinite(amount) and amount > 0 else 0.0


def _asset_sort_key(asset: str) -> tuple[int, str]:
    try:
        priority = COMMON_ASSETS.index(asset)
    except ValueError:
        priority = len(COMMON_ASSETS)
    return priority, asset


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Demo Trading Dashboard</title>
  <style>
    :root { color-scheme: dark; --bg:#0b1220; --panel:#121c2d; --line:#26364d; --muted:#91a1b8; --text:#edf3fb; --accent:#62d5a5; --red:#ff7f87; --amber:#f5c66b; }
    * { box-sizing:border-box; }
    body { margin:0; background:radial-gradient(ellipse at top,#17253a,var(--bg) 60%); color:var(--text); font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; }
    main { max-width:1240px; margin:auto; padding:28px 20px 56px; }
    header { display:flex; align-items:flex-start; justify-content:space-between; gap:20px; margin-bottom:22px; }
    h1 { margin:0 0 5px; font-size:clamp(24px,4vw,34px); letter-spacing:-.03em; }
    h2 { margin:0 0 14px; font-size:17px; }
    p { margin:4px 0; color:var(--muted); }
    .badge { display:inline-flex; align-items:center; gap:8px; border:1px solid #29664f; border-radius:999px; padding:7px 12px; color:var(--accent); background:#10251f; font-weight:700; white-space:nowrap; }
    .badge:before { content:""; width:8px; height:8px; border-radius:50%; background:currentColor; }
    .controls,.panel { background:rgba(18,28,45,.94); border:1px solid var(--line); border-radius:16px; padding:18px; box-shadow:0 10px 30px #0002; }
    .controls { display:flex; flex-wrap:wrap; align-items:end; gap:12px; margin-bottom:16px; }
    label { color:var(--muted); font-size:13px; display:flex; flex-direction:column; gap:6px; }
    select,button { font:inherit; border-radius:9px; border:1px solid var(--line); padding:10px 12px; color:var(--text); background:#0d1726; }
    button { cursor:pointer; font-weight:700; background:#1b2c43; transition:filter .15s,transform .15s; }
    button:hover:not(:disabled) { filter:brightness(1.2); transform:translateY(-1px); }
    button.primary { color:#08150f; border-color:var(--accent); background:var(--accent); }
    button.danger { border-color:#87464f; color:#ffd9dc; background:#45242a; }
    button:disabled { opacity:.45; cursor:not-allowed; }
    .check { flex-direction:row; align-items:center; padding:0 4px 10px; }
    .grid { display:grid; grid-template-columns:repeat(12,minmax(0,1fr)); gap:16px; }
    .span-4 { grid-column:span 4; } .span-5 { grid-column:span 5; } .span-7 { grid-column:span 7; } .span-8 { grid-column:span 8; } .span-12 { grid-column:span 12; }
    .metrics { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }
    .metric { padding:12px; border-radius:11px; background:#0d1726; border:1px solid #1d2b40; min-width:0; }
    .metric span { display:block; color:var(--muted); font-size:12px; }
    .metric strong { display:block; margin-top:4px; font-size:17px; overflow-wrap:anywhere; }
    .row { display:flex; justify-content:space-between; gap:12px; padding:8px 0; border-bottom:1px solid #202e42; }
    .row:last-child { border-bottom:0; } .row span:first-child { color:var(--muted); }
    .pill { display:inline-block; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:800; background:#233047; }
    .BUY,.APPROVED,.EXECUTED { color:var(--accent); background:#123328; }
    .SELL,.REJECTED,.FAILED { color:var(--red); background:#3b2028; }
    .HOLD,.SKIPPED,.DRY_RUN { color:var(--amber); background:#392f1c; }
    .list { margin:0; padding-left:19px; } .list li { margin:5px 0; }
    .subtle { color:var(--muted); font-size:13px; }
    .status { min-height:24px; margin:0 0 12px; color:var(--muted); }
    .table-wrap { overflow:auto; }
    table { border-collapse:collapse; width:100%; min-width:580px; text-align:left; }
    th,td { padding:10px 8px; border-bottom:1px solid #202e42; vertical-align:top; }
    th { color:var(--muted); font-size:12px; font-weight:600; }
    td { font-size:13px; }
    .warning { color:var(--amber); border-left:3px solid var(--amber); padding:9px 12px; background:#241f16; border-radius:5px; font-size:13px; }
    @media (max-width:850px) { .span-4,.span-5,.span-7,.span-8 { grid-column:span 12; } header { flex-direction:column; } }
    @media (max-width:560px) { main { padding:18px 12px 36px; } .controls { align-items:stretch; } .controls>* { flex:1 1 100%; } .check { padding:5px 0; } .metrics { grid-template-columns:repeat(2,minmax(0,1fr)); } }
  </style>
</head>
<body>
<main>
  <header>
    <div><h1>Demo Trading Dashboard</h1><p>Closed-candle analysis · deterministic risk checks · no live trading</p></div>
    <div class="badge" id="environmentBadge">Checking environment…</div>
  </header>
  <div class="controls">
    <label>Symbol<select id="symbol"><option>BTC/USDT</option><option>ETH/USDT</option><option>BNB/USDT</option></select></label>
    <label>Timeframe<select id="timeframe"><option>1h</option><option>15m</option><option>4h</option><option>1d</option></select></label>
    <button class="primary" id="analyzeButton">Run Analysis &amp; Risk Check</button>
    <button id="dryRunButton">Dry Run Order</button>
    <label class="check"><input type="checkbox" id="dryRunToggle" checked> Dry run (default)</label>
    <label class="check"><input type="checkbox" id="confirmToggle"> I explicitly confirm a Testnet order</label>
    <button class="danger" id="executeButton">Execute Demo Order</button>
  </div>
  <p class="warning">Orders are disabled by default. A real order can only target Binance Spot Testnet and requires both ALLOW_TESTNET_EXECUTION=True and explicit confirmation.</p>
  <p class="status" id="statusLine" role="status">Ready. Run an analysis to populate the dashboard.</p>
  <section class="grid">
    <article class="panel span-4">
      <h2>Demo account balances</h2>
      <p class="subtle" id="balanceMessage">Loading testnet balances…</p>
      <div id="balances"></div>
    </article>
    <article class="panel span-8">
      <h2>Market snapshot</h2>
      <p class="subtle" id="marketLabel">No snapshot loaded.</p>
      <div class="metrics" id="marketMetrics"></div>
    </article>
    <article class="panel span-5">
      <h2>Technical Analyst</h2>
      <div class="row"><span>Signal / trend</span><strong id="signal">—</strong></div>
      <div class="row"><span>Confidence</span><strong id="confidence">—</strong></div>
      <div class="row"><span>Rationale</span><span id="rationale">Run analysis to view.</span></div>
      <div class="row"><span>Risk levels</span><span id="riskLevels">—</span></div>
      <h3 class="subtle">Key observations</h3>
      <ul class="list" id="observations"></ul>
    </article>
    <article class="panel span-7">
      <h2>Risk Manager</h2>
      <div class="metrics" id="riskMetrics"></div>
      <h3 class="subtle">Deterministic checks</h3>
      <ul class="list" id="riskReasons"></ul>
    </article>
    <article class="panel span-12">
      <h2>Recent runs &amp; order log</h2>
      <div class="table-wrap">
        <table><thead><tr><th>Time (UTC)</th><th>Action</th><th>Status</th><th>Details</th></tr></thead><tbody id="logRows"><tr><td colspan="4" class="subtle">No activity yet.</td></tr></tbody></table>
      </div>
    </article>
    <article class="panel span-12">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
        <div><h2>Autopilot &amp; continuous report</h2><p class="subtle" id="autopilotStatus">Checking worker status…</p></div>
        <button id="generateReportButton">Generate Report Now / Refresh</button>
      </div>
      <div class="metrics" id="reportMetrics"></div>
      <p class="subtle" id="portfolioReport"></p>
      <h3 class="subtle">Persistent autopilot events</h3>
      <div class="table-wrap">
        <table><thead><tr><th>Time (UTC)</th><th>Symbol / timeframe</th><th>Event</th><th>Signal / risk</th><th>Execution</th></tr></thead><tbody id="autopilotRows"><tr><td colspan="5" class="subtle">No persistent events yet.</td></tr></tbody></table>
      </div>
    </article>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
let config = {allow_testnet_execution:false, use_testnet:true, autopilot_enabled:false, execution_available:false};
let latest = null;
function text(id, value) { $(id).textContent = value == null || value === "" ? "—" : String(value); }
function fmt(value, digits=6) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toLocaleString(undefined,{maximumFractionDigits:digits}) : "—";
}
function setStatus(message, bad=false) {
  text("statusLine", message);
  $("statusLine").style.color = bad ? "var(--red)" : "var(--muted)";
}
async function request(path, body) {
  const options = body === undefined ? {} : {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Request failed.");
  return data;
}
function metric(parent, label, value) {
  const box = document.createElement("div");
  box.className = "metric";
  const name = document.createElement("span");
  name.textContent = label;
  const amount = document.createElement("strong");
  amount.textContent = value == null ? "—" : String(value);
  box.append(name, amount);
  parent.append(box);
}
function renderBalances(data) {
  text("balanceMessage", data.message || "");
  const root = $("balances");
  root.replaceChildren();
  for (const asset of (data.assets || [])) {
    const row = document.createElement("div");
    row.className = "row";
    const name = document.createElement("span");
    name.textContent = asset.asset;
    const value = document.createElement("strong");
    value.textContent = `${fmt(asset.free,8)} free · ${fmt(asset.total,8)} total`;
    row.append(name,value);
    root.append(row);
  }
}
function renderLatest(data) {
  latest = data;
  const market = data.market_snapshot || {};
  const indicators = market.indicators || {};
  const sr = market.support_resistance || {};
  text("marketLabel", `${market.symbol || "—"} · ${market.timeframe || "—"} · ${market.last_closed_timestamp || "—"}`);
  const marketRoot = $("marketMetrics");
  marketRoot.replaceChildren();
  for (const [label,value] of [
    ["Last close",fmt(market.last_close_price,8)],["EMA_20",fmt(indicators.EMA_20)],
    ["EMA_50",fmt(indicators.EMA_50)],["RSI_14",fmt(indicators.RSI_14,2)],
    ["MACD",fmt(indicators.MACD)],["ATR_14",fmt(indicators.ATR_14)],
    ["Support",fmt(sr.support,8)],["Resistance",fmt(sr.resistance,8)]
  ]) metric(marketRoot,label,value);

  const ta = data.technical_analysis || {};
  const signal = $("signal");
  signal.replaceChildren();
  const signalPill = document.createElement("span");
  signalPill.className = `pill ${ta.signal || ""}`;
  signalPill.textContent = `${ta.signal || "—"} · ${ta.trend || "—"}`;
  signal.append(signalPill);
  text("confidence", ta.confidence == null ? "—" : `${ta.confidence}%`);
  text("rationale", ta.rationale || "—");
  const levels = ta.risk_levels || {};
  text("riskLevels", `Entry ${fmt(levels.suggested_entry,8)} · SL ${fmt(levels.stop_loss,8)} · TP ${fmt(levels.take_profit,8)}`);
  const observationRoot = $("observations");
  observationRoot.replaceChildren();
  for (const observation of (ta.key_observations || [])) {
    const item = document.createElement("li");
    item.textContent = observation;
    observationRoot.append(item);
  }

  const risk = data.risk_decision || {};
  const riskRoot = $("riskMetrics");
  riskRoot.replaceChildren();
  for (const [label,value] of [
    ["Decision",risk.decision],["Approved",risk.approved],
    ["Position quote",fmt(risk.position_size_quote,8)],
    ["Position base",fmt(risk.position_size_base,10)],
    ["Risk / reward",fmt(risk.risk_reward_ratio,4)]
  ]) metric(riskRoot,label,value);
  const reasonRoot = $("riskReasons");
  reasonRoot.replaceChildren();
  for (const reason of (risk.reasons || [])) {
    const item = document.createElement("li");
    item.textContent = reason;
    reasonRoot.append(item);
  }
}
function renderLogs(rows) {
  const body = $("logRows");
  body.replaceChildren();
  if (!rows || rows.length === 0) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 4;
    cell.className = "subtle";
    cell.textContent = "No activity yet.";
    row.append(cell);
    body.append(row);
    return;
  }
  for (const entry of rows) {
    const row = document.createElement("tr");
    for (const value of [entry.time,entry.action,entry.status,entry.message]) {
      const cell = document.createElement("td");
      cell.textContent = value || "—";
      if (value === entry.status) {
        const pill = document.createElement("span");
        pill.className = `pill ${entry.status || ""}`;
        pill.textContent = entry.status || "—";
        cell.replaceChildren(pill);
      }
      row.append(cell);
    }
    body.append(row);
  }
}
function renderAutopilot(data) {
  const status = data.status || {};
  text("autopilotStatus", `Worker ${status.worker_status || "UNKNOWN"} · configured ${status.enabled ? "ON" : "OFF"} · ${status.last_cycle_at ? "last cycle " + status.last_cycle_at : "no cycle recorded"}`);
  const report = data.latest_report;
  const metrics = $("reportMetrics");
  metrics.replaceChildren();
  if (report) {
    for (const [label,value] of [
      ["Cycles (24h)",report.total_cycles],["LLM calls",report.llm_calls],
      ["Skipped / saved",report.token_saved_cycles],["Demo buys",report.executed_demo_buys],
      ["Demo sells",report.executed_demo_sells],["Portfolio USDT",report.testnet_portfolio && report.testnet_portfolio.portfolio_value_quote]
    ]) metric(metrics,label,value);
    text("portfolioReport", `Report generated ${report.generated_at || "—"} · ${report.testnet_portfolio && report.testnet_portfolio.reason ? report.testnet_portfolio.reason : "Portfolio value is an estimate based on available Testnet ticker prices."}`);
  } else {
    text("portfolioReport","No report generated yet. Use Generate Report Now / Refresh.");
  }
  const body = $("autopilotRows");
  body.replaceChildren();
  const events = data.recent_events || [];
  if (!events.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.className = "subtle";
    cell.textContent = "No persistent events yet.";
    row.append(cell);
    body.append(row);
    return;
  }
  for (const entry of events) {
    const risk = entry.risk_decision || {};
    const riskName = typeof risk === "object" ? risk.decision : risk;
    const row = document.createElement("tr");
    for (const value of [
      entry.timestamp,
      `${entry.symbol || "—"} · ${entry.timeframe || "—"}`,
      entry.event_type === "TOKEN_SAVED" ? `TOKEN_SAVED · ${entry.token_saved_reason || "—"}` : entry.event_type,
      `${entry.signal || "—"} · ${riskName || "—"}`,
      entry.execution_status
    ]) {
      const cell = document.createElement("td");
      cell.textContent = value || "—";
      row.append(cell);
    }
    body.append(row);
  }
}
async function refreshState() {
  const state = await request("/api/state");
  if (state.latest_run) renderLatest(state.latest_run);
  renderLogs(state.recent_logs);
}
async function refreshAutopilot() {
  renderAutopilot(await request("/api/autopilot"));
}
async function refreshBalances() {
  try { renderBalances(await request("/api/balances")); }
  catch (error) { text("balanceMessage", error.message); }
}
async function loadConfig() {
  config = await request("/api/config");
  const execText = config.allow_testnet_execution ? "EXECUTION OPTED IN" : "EXECUTION OFF";
  const autopilotText = config.autopilot_enabled ? "AUTOPILOT ON" : "AUTOPILOT OFF";
  text("environmentBadge", `${config.use_testnet ? "BINANCE SPOT TESTNET" : "TESTNET DISABLED"} · ${execText} · ${autopilotText}`);
  $("executeButton").disabled = !config.execution_available;
  updateExecutionControls();
}
function updateExecutionControls() {
  const dry = $("dryRunToggle").checked;
  $("confirmToggle").disabled = dry || !config.allow_testnet_execution;
  $("executeButton").textContent = dry ? "Execute Demo Order (Dry Run)" : "Execute Demo Order (Testnet)";
  $("executeButton").disabled = !config.execution_available || (!dry && (!config.allow_testnet_execution || !config.use_testnet));
}
async function runAnalysis() {
  setStatus("Fetching closed candles and running the agent pipeline…");
  $("analyzeButton").disabled = true;
  try {
    const data = await request("/api/analyze",{symbol:$("symbol").value,timeframe:$("timeframe").value});
    renderLatest(data);
    await refreshState();
    await refreshAutopilot();
    await refreshBalances();
    setStatus("Analysis and risk check complete.");
  } catch (error) { setStatus(error.message,true); }
  finally { $("analyzeButton").disabled = false; }
}
async function dryRun() {
  setStatus("Validating approved sizing without submitting an order…");
  try {
    const result = await request("/api/dry-run",{});
    await refreshState();
    await refreshAutopilot();
    setStatus(`${result.status}: ${(result.reasons || []).join(" ")}`);
  } catch (error) { setStatus(error.message,true); }
}
async function executeFromControl() {
  const dry = $("dryRunToggle").checked;
  const confirm = $("confirmToggle").checked;
  if (!dry && (!confirm || !window.confirm("Submit this market order to Binance Spot Testnet?"))) {
    setStatus("Execution cancelled; no order was submitted.");
    return;
  }
  setStatus(dry ? "Running a no-order validation…" : "Submitting the explicitly confirmed Testnet order…");
  try {
    const result = await request("/api/execute",{dry_run:dry,confirm:!dry && confirm});
    await refreshState();
    await refreshAutopilot();
    if (result.status === "EXECUTED") await refreshBalances();
    setStatus(`${result.status}: ${(result.reasons || []).join(" ")}`,result.status === "FAILED");
  } catch (error) { setStatus(error.message,true); }
}
async function generateReport() {
  $("generateReportButton").disabled = true;
  setStatus("Generating the 24-hour report and refreshing Testnet portfolio…");
  try {
    await request("/api/autopilot/report",{});
    await refreshAutopilot();
    setStatus("Autopilot report generated and refreshed.");
  } catch (error) { setStatus(error.message,true); }
  finally { $("generateReportButton").disabled = false; }
}
$("analyzeButton").addEventListener("click",runAnalysis);
$("dryRunButton").addEventListener("click",dryRun);
$("executeButton").addEventListener("click",executeFromControl);
$("dryRunToggle").addEventListener("change",updateExecutionControls);
$("confirmToggle").addEventListener("change",updateExecutionControls);
$("generateReportButton").addEventListener("click",generateReport);
loadConfig().catch(error => setStatus(error.message,true));
refreshBalances();
refreshState().catch(() => {});
refreshAutopilot().catch(() => {});
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
