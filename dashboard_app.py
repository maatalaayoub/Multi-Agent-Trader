"""Authenticated, loopback-only FastAPI dashboard for the demo trading pipeline.

Every API request requires a bearer token. Keep the dashboard bound to localhost
as defense in depth; network access still requires proper authentication.
"""

import hmac
import ipaddress
import math
import subprocess
import sys
import threading
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ccxt
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

import autopilot as autopilot_service
from agents.risk_manager import evaluate_risk
from agents.technical_analyst import analyze_market
from config import (
    ALLOW_TESTNET_EXECUTION,
    AUTOPILOT_ENABLED,
    DASHBOARD_API_TOKEN,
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
DASHBOARD_HOST = "127.0.0.1"
PROJECT_ROOT = Path(__file__).resolve().parent
AUTOPILOT_WORKER_LOG_PATH = PROJECT_ROOT / "logs" / "autopilot_worker.log"
AUTOPILOT_PROCESS_LOCK = threading.Lock()
AUTOPILOT_PROCESS: subprocess.Popen | None = None
AUTOPILOT_LOG_HANDLE = None
EXECUTION_IDEMPOTENCY_LOCK = threading.Lock()
CONSUMED_EXECUTION_REQUEST_IDS: set[str] = set()
CONSUMED_ANALYSIS_RUN_IDS: set[str] = set()


def _is_loopback_host(host: str | None) -> bool:
    """Return True only for a loopback DNS name or numeric loopback address."""
    if not isinstance(host, str):
        return False
    normalized = host.strip().lower()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if normalized in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _validate_dashboard_startup_host(host: str) -> None:
    """Fail before direct uvicorn startup if the bind host is not loopback."""
    if not _is_loopback_host(host):
        raise RuntimeError(
            "Dashboard startup refused: host must be loopback "
            "(127.0.0.1/localhost/::1), never 0.0.0.0 or an external interface."
        )


class LoopbackOnlyMiddleware:
    """Reject HTTP scopes served by a non-loopback ASGI bind address."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            server = scope.get("server")
            if isinstance(server, (tuple, list)) and server:
                bind_host = str(server[0])
                if (
                    bind_host
                    and bind_host not in {"testclient", "testserver"}
                    and not _is_loopback_host(bind_host)
                ):
                    await JSONResponse(
                        status_code=403,
                        content={
                            "detail": (
                                "Dashboard serving refused: bind host must be loopback."
                            )
                        },
                    )(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class DashboardAPITokenMiddleware:
    """Require the configured bearer token on every dashboard API request."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if scope.get("type") == "http" and (
            path == "/api" or path.startswith("/api/")
        ):
            if not DASHBOARD_API_TOKEN:
                await JSONResponse(
                    status_code=503,
                    content={"detail": "Dashboard API authentication is not configured."},
                )(scope, receive, send)
                return

            authorization = next(
                (
                    value
                    for name, value in scope.get("headers", [])
                    if name.lower() == b"authorization"
                ),
                b"",
            )
            scheme, separator, supplied_token = authorization.partition(b" ")
            if (
                not separator
                or scheme.lower() != b"bearer"
                or not hmac.compare_digest(
                    supplied_token.strip(), DASHBOARD_API_TOKEN.encode("utf-8")
                )
            ):
                await JSONResponse(
                    status_code=401,
                    content={"detail": "Dashboard API authentication is required."},
                    headers={"WWW-Authenticate": "Bearer"},
                )(scope, receive, send)
                return

        await self.app(scope, receive, send)


app = FastAPI(
    title="Multi-Agent Demo Trading Dashboard",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(LoopbackOnlyMiddleware)
app.add_middleware(DashboardAPITokenMiddleware)


class AnalysisRequest(BaseModel):
    symbol: str = DEFAULT_SYMBOL
    timeframe: str = DEFAULT_TIMEFRAME


class ExecutionRequest(BaseModel):
    dry_run: bool = True
    confirm: bool = False
    request_id: str | None = None
    analysis_run_id: str | None = None


class AutopilotStartRequest(BaseModel):
    confirm_execution: bool = False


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
    try:
        managed_running = _managed_autopilot_running()
        status = autopilot_service.get_autopilot_status()
        status["dashboard_process_running"] = managed_running
        if managed_running:
            status["worker_status"] = "RUNNING"
        return {
            "status": status,
            "recent_events": autopilot_service.read_recent_events(limit=20),
            "latest_report": autopilot_service.read_latest_report(),
        }
    except autopilot_service.EventLogError:
        raise HTTPException(
            status_code=503, detail="Could not read persistent autopilot data."
        ) from None


@app.post("/api/autopilot/start")
def start_autopilot_worker(
    request: AutopilotStartRequest,
) -> dict[str, Any]:
    global AUTOPILOT_PROCESS, AUTOPILOT_LOG_HANDLE
    if not USE_TESTNET:
        raise HTTPException(
            status_code=403, detail="Autopilot is restricted to Binance Spot Testnet."
        )
    if not AUTOPILOT_ENABLED:
        raise HTTPException(
            status_code=409,
            detail="Set AUTOPILOT_ENABLED=True in .env and restart the dashboard first.",
        )
    if ALLOW_TESTNET_EXECUTION and not request.confirm_execution:
        raise HTTPException(
            status_code=400,
            detail="Explicitly confirm autonomous Testnet execution before starting.",
        )

    with AUTOPILOT_PROCESS_LOCK:
        if AUTOPILOT_PROCESS is not None and AUTOPILOT_PROCESS.poll() is None:
            return {
                "status": "RUNNING",
                "started": False,
                "pid": AUTOPILOT_PROCESS.pid,
                "message": "The dashboard-managed autopilot worker is already running.",
            }
        _close_autopilot_log_locked()
        try:
            AUTOPILOT_WORKER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            AUTOPILOT_LOG_HANDLE = AUTOPILOT_WORKER_LOG_PATH.open(
                "a", encoding="utf-8"
            )
            AUTOPILOT_PROCESS = subprocess.Popen(
                [sys.executable, str(PROJECT_ROOT / "autopilot.py")],
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=AUTOPILOT_LOG_HANDLE,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, ValueError) as error:
            _close_autopilot_log_locked()
            AUTOPILOT_PROCESS = None
            raise HTTPException(
                status_code=500,
                detail=f"Could not start autopilot ({type(error).__name__}).",
            ) from None
        return {
            "status": "STARTING",
            "started": True,
            "pid": AUTOPILOT_PROCESS.pid,
            "message": "Autopilot worker started; it will write output to logs/autopilot_worker.log.",
        }


@app.post("/api/autopilot/stop")
def stop_autopilot_worker() -> dict[str, Any]:
    global AUTOPILOT_PROCESS
    with AUTOPILOT_PROCESS_LOCK:
        process = AUTOPILOT_PROCESS
        if process is None or process.poll() is not None:
            _close_autopilot_log_locked()
            AUTOPILOT_PROCESS = None
            return {"status": "STOPPED", "stopped": False}
        try:
            process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        except OSError as error:
            raise HTTPException(
                status_code=500,
                detail=f"Could not stop autopilot ({type(error).__name__}).",
            ) from None
        finally:
            if process.poll() is not None:
                AUTOPILOT_PROCESS = None
                _close_autopilot_log_locked()
        return {"status": "STOPPED", "stopped": True}


@app.post("/api/autopilot/report")
def generate_autopilot_report() -> dict[str, Any]:
    try:
        return autopilot_service.build_periodic_report(hours=24)
    except (autopilot_service.EventLogError, ValueError):
        raise HTTPException(
            status_code=502, detail="Could not generate the autopilot report."
        ) from None


def _managed_autopilot_running() -> bool:
    global AUTOPILOT_PROCESS
    with AUTOPILOT_PROCESS_LOCK:
        if AUTOPILOT_PROCESS is None:
            return False
        if AUTOPILOT_PROCESS.poll() is None:
            return True
        AUTOPILOT_PROCESS = None
        _close_autopilot_log_locked()
        return False


def _close_autopilot_log_locked() -> None:
    global AUTOPILOT_LOG_HANDLE
    if AUTOPILOT_LOG_HANDLE is not None:
        AUTOPILOT_LOG_HANDLE.close()
        AUTOPILOT_LOG_HANDLE = None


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
        "analysis_run_id": uuid.uuid4().hex,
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
    if request.dry_run:
        return _run_execution(dry_run=True, confirm=False)

    request_id = request.request_id.strip() if isinstance(request.request_id, str) else ""
    if len(request_id) < 8 or len(request_id) > 128 or any(
        character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        "0123456789._:-"
        for character in request_id
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "A valid request_id of 8 to 128 letters, digits, ., _, -, or : "
                "is required for Testnet execution."
            ),
        )
    analysis_run_id = (
        request.analysis_run_id.strip()
        if isinstance(request.analysis_run_id, str)
        else ""
    )
    if (
        len(analysis_run_id) != 32
        or any(character not in "0123456789abcdef" for character in analysis_run_id)
    ):
        raise HTTPException(
            status_code=400,
            detail="A valid server-issued analysis_run_id is required.",
        )
    if not request.confirm:
        raise HTTPException(
            status_code=400, detail="Explicit order confirmation is required."
        )
    if not USE_TESTNET:
        raise HTTPException(
            status_code=403, detail="Execution is restricted to Binance Testnet."
        )
    if not ALLOW_TESTNET_EXECUTION:
        raise HTTPException(
            status_code=403,
            detail="Testnet execution is disabled in configuration.",
        )

    with STATE_LOCK:
        latest = LATEST_RUN
        if latest is None:
            raise HTTPException(
                status_code=409, detail="Run analysis before requesting an order."
            )
        if latest.get("analysis_run_id") != analysis_run_id:
            raise HTTPException(
                status_code=409,
                detail="The analysis run is stale or does not match the latest approval.",
            )
        risk_decision = latest.get("risk_decision")
        if (
            not isinstance(risk_decision, Mapping)
            or risk_decision.get("approved") is not True
            or risk_decision.get("decision") != "APPROVED"
        ):
            raise HTTPException(
                status_code=409,
                detail="The current analysis run does not contain an approved decision.",
            )

        with EXECUTION_IDEMPOTENCY_LOCK:
            if request_id in CONSUMED_EXECUTION_REQUEST_IDS:
                raise HTTPException(
                    status_code=409,
                    detail="This execution request ID has already been consumed.",
                )
            if analysis_run_id in CONSUMED_ANALYSIS_RUN_IDS:
                raise HTTPException(
                    status_code=409,
                    detail="This analysis run has already been used for an execution request.",
                )
            CONSUMED_EXECUTION_REQUEST_IDS.add(request_id)
            CONSUMED_ANALYSIS_RUN_IDS.add(analysis_run_id)

    return _run_execution(
        dry_run=False,
        confirm=request.confirm,
        latest_run=latest,
    )


def _run_execution(
    dry_run: bool,
    confirm: bool,
    *,
    latest_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if execute_demo_order is None:
        raise HTTPException(
            status_code=503, detail="The execution agent is unavailable."
        )
    if latest_run is None:
        with STATE_LOCK:
            latest = LATEST_RUN
    else:
        latest = latest_run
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
    :root { color-scheme:light; --bg:#f4f7fb; --panel:#fff; --line:#dce4ee; --muted:#66758a; --text:#17263a; --accent:#14865d; --red:#c13d4b; --amber:#9a6500; --blue:#2563a6; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; }
    main { max-width:1320px; margin:auto; padding:24px 24px 36px; }
    header { display:flex; align-items:center; justify-content:space-between; gap:24px; margin-bottom:22px; padding:20px 24px; background:var(--panel); border:1px solid var(--line); border-radius:5px; }
    .brand { display:flex; align-items:center; gap:14px; min-width:0; }
    .brand-mark { width:48px; height:48px; display:grid; place-items:center; flex:0 0 auto; border-radius:5px; color:#fff; background:#174c7e; }
    .brand-mark svg { width:26px; height:26px; }
    .header-copy { min-width:0; }
    .header-kicker { margin:0 0 2px; color:var(--blue); font-size:10px; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
    h1 { margin:0; font-size:clamp(22px,3vw,30px); letter-spacing:-.035em; line-height:1.2; }
    .header-subtitle { margin:5px 0 0; font-size:13px; }
    .header-meta { display:flex; max-width:42%; flex-direction:column; align-items:flex-end; gap:5px; }
    .header-meta .badge { white-space:normal; }
    .meta-label { color:var(--muted); font-size:10px; font-weight:750; letter-spacing:.08em; text-transform:uppercase; }
    h2 { display:flex; align-items:center; gap:9px; margin:0 0 14px; font-size:17px; }
    h2 svg { width:19px; height:19px; color:var(--blue); flex:0 0 auto; }
    p { margin:4px 0; color:var(--muted); }
    .badge { display:inline-flex; align-items:center; gap:8px; border:1px solid #b9dfcd; border-radius:5px; padding:7px 12px; color:#126c49; background:#eff9f3; font-weight:700; white-space:nowrap; }
    .badge:before { content:""; width:8px; height:8px; border-radius:50%; background:currentColor; }
    .controls,.panel { background:var(--panel); border:1px solid var(--line); border-radius:5px; padding:18px; }
    .controls { display:flex; flex-wrap:wrap; align-items:end; gap:12px; margin-bottom:16px; }
    .autopilot-controls { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
    label { color:var(--muted); font-size:13px; display:flex; flex-direction:column; gap:6px; }
    select,button { font:inherit; border-radius:5px; border:1px solid #cbd6e2; padding:10px 12px; color:var(--text); background:#fff; }
    .controls input { min-width:240px; padding:10px 12px; border:1px solid #cbd6e2; border-radius:5px; color:var(--text); background:#fff; font:inherit; }
    button { cursor:pointer; font-weight:700; background:#f7f9fc; transition:background .15s,border-color .15s; }
    button:hover:not(:disabled) { background:#edf3f9; border-color:#9eafc2; }
    button:focus-visible,input:focus-visible,select:focus-visible { outline:3px solid #9cc8f3; outline-offset:2px; }
    button.primary { color:#fff; border-color:#174c7e; background:#174c7e; }
    button.primary:hover:not(:disabled) { background:#103c67; }
    button.danger { border-color:#e4bfc3; color:#a83240; background:#fff7f7; }
    button svg { width:16px; height:16px; vertical-align:-3px; margin-right:6px; }
    button:disabled { opacity:.45; cursor:not-allowed; }
    .check { flex-direction:row; align-items:center; padding:0 4px 10px; }
    .grid { display:grid; grid-template-columns:repeat(12,minmax(0,1fr)); gap:16px; }
    .span-4 { grid-column:span 4; } .span-5 { grid-column:span 5; } .span-7 { grid-column:span 7; } .span-8 { grid-column:span 8; } .span-12 { grid-column:span 12; }
    .metrics { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }
    .metric { padding:12px; border-radius:5px; background:#f8fafc; border:1px solid var(--line); min-width:0; }
    .metric span { display:block; color:var(--muted); font-size:12px; }
    .metric strong { display:block; margin-top:4px; font-size:17px; overflow-wrap:anywhere; }
    .row { display:flex; justify-content:space-between; gap:12px; padding:8px 0; border-bottom:1px solid #e8edf3; }
    .row:last-child { border-bottom:0; } .row span:first-child { color:var(--muted); }
    .pill { display:inline-block; padding:3px 9px; border-radius:5px; font-size:12px; font-weight:800; background:#eef2f6; }
    .BUY,.APPROVED,.EXECUTED { color:#126c49; background:#e8f6ee; }
    .SELL,.REJECTED,.FAILED { color:#a83240; background:#fff0f1; }
    .HOLD,.SKIPPED,.DRY_RUN { color:#805600; background:#fff6df; }
    .list { margin:0; padding-left:19px; } .list li { margin:5px 0; }
    .subtle { color:var(--muted); font-size:13px; }
    .status { min-height:24px; margin:0 0 12px; color:var(--muted); }
    .table-wrap { overflow:auto; }
    table { border-collapse:collapse; width:100%; min-width:580px; text-align:left; }
    th,td { padding:10px 8px; border-bottom:1px solid #e8edf3; vertical-align:top; }
    th { color:var(--muted); font-size:12px; font-weight:600; }
    td { font-size:13px; }
    .warning { color:#805600; border-left:3px solid #d59a22; padding:9px 12px; background:#fff8e7; border-radius:5px; font-size:13px; }
    .asset-list { margin-top:12px; }
    .asset-toolbar { display:flex; align-items:end; gap:10px; margin-top:14px; }
    .asset-search { flex:1 1 auto; min-width:0; }
    .asset-page-size { flex:0 0 112px; }
    .asset-toolbar input,.asset-toolbar select { width:100%; min-width:0; padding:9px 10px; border:1px solid #cbd6e2; border-radius:5px; background:#fff; color:var(--text); font:inherit; }
    .asset-heading,.asset-row { display:grid; grid-template-columns:minmax(125px,1.3fr) minmax(100px,1fr) minmax(100px,1fr); align-items:center; gap:12px; }
    .asset-heading { padding:0 8px 8px; color:var(--muted); font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
    .asset-row { padding:10px 8px; border-top:1px solid #e8edf3; }
    .asset-name { display:flex; align-items:center; gap:10px; min-width:0; }
    .asset-icon { display:grid; place-items:center; width:36px; height:36px; flex:0 0 auto; overflow:hidden; border:1px solid #e6ebf1; border-radius:50%; font-size:12px; font-weight:800; color:#fff; background:#52677f; }
    .asset-icon.btc { background:#e89422; } .asset-icon.eth { background:#6275b8; } .asset-icon.bnb { background:#c99516; } .asset-icon.usdt { background:#299878; }
    .asset-icon img { display:none; width:100%; height:100%; object-fit:cover; }
    .asset-icon.has-image { color:transparent; background:#fff; }
    .asset-icon.has-image img { display:block; }
    .asset-symbol { display:block; font-weight:750; line-height:1.2; }
    .asset-fullname { display:block; margin-top:3px; color:var(--muted); font-size:11px; }
    .asset-amount { text-align:right; font-size:13px; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
    .asset-empty { grid-column:1/-1; padding:18px 8px; border-top:1px solid #e8edf3; color:var(--muted); font-size:13px; }
    .asset-pagination { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-top:12px; }
    .asset-page-info { color:var(--muted); font-size:11px; }
    .asset-pagination button { padding:6px 9px; font-size:12px; }
    .asset-pagination button:disabled { opacity:.45; }
    .skeleton { position:relative; overflow:hidden; background:#e9eef4; border-radius:4px; }
    .skeleton:after { position:absolute; inset:0; content:""; transform:translateX(-100%); background:linear-gradient(90deg,transparent,rgba(255,255,255,.72),transparent); animation:shimmer 1.35s infinite; }
    @keyframes shimmer { to { transform:translateX(100%); } }
    .skeleton-circle { width:36px; height:36px; border-radius:50%; }
    .skeleton-line { height:10px; }
    .skeleton-name { width:66px; margin-bottom:6px; }
    .skeleton-subtitle { width:44px; height:8px; }
    .skeleton-number { width:72px; height:12px; justify-self:end; }
    .loading-spinner { display:inline-block; width:15px; height:15px; margin-right:8px; vertical-align:-3px; border:2px solid currentColor; border-right-color:transparent; border-radius:50%; animation:spin .7s linear infinite; }
    @keyframes spin { to { transform:rotate(360deg); } }
    button.is-loading { cursor:wait; }
    .confirm-dialog { width:min(440px,calc(100% - 32px)); padding:0; border:1px solid var(--line); border-radius:5px; color:var(--text); background:#fff; }
    .confirm-dialog::backdrop { background:rgba(19,34,52,.48); }
    .dialog-content { position:relative; padding:26px; }
    .dialog-close { position:absolute; top:12px; right:12px; width:34px; height:34px; padding:0; border:0; background:transparent; color:var(--muted); font-size:22px; }
    .dialog-icon { display:grid; place-items:center; width:42px; height:42px; margin-bottom:16px; border-radius:5px; color:#805600; background:#fff5da; }
    .dialog-icon svg { width:23px; height:23px; }
    .dialog-eyebrow { margin:0 0 5px; color:var(--muted); font-size:11px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; }
    .dialog-content h2 { margin:0 0 8px; font-size:21px; }
    .dialog-copy { margin:0; line-height:1.6; }
    .dialog-actions { display:flex; justify-content:flex-end; gap:10px; margin-top:24px; }
    .dialog-actions .primary { color:#fff; border-color:#174c7e; background:#174c7e; }
    @media (prefers-reduced-motion:reduce) { *,*:before,*:after { scroll-behavior:auto !important; animation-duration:.01ms !important; animation-iteration-count:1 !important; } }
    footer { border-top:1px solid var(--line); background:#fff; }
    .footer-inner { display:flex; justify-content:space-between; align-items:center; gap:16px; max-width:1240px; margin:auto; padding:18px 20px; color:var(--muted); font-size:12px; }
    .footer-mark { display:inline-flex; align-items:center; gap:7px; color:#42536a; font-weight:700; }
    .footer-mark svg { width:16px; height:16px; color:var(--blue); }
    @media (max-width:1000px) { .span-4,.span-5,.span-7,.span-8 { grid-column:span 12; } }
    @media (max-width:650px) { main { padding:14px 12px 24px; } header { flex-direction:column; align-items:flex-start; padding:16px; } .header-meta { align-items:flex-start; } .brand { align-items:flex-start; } .badge { white-space:normal; } .controls { align-items:stretch; } .controls>* { flex:1 1 100%; } .check { padding:5px 0; } .metrics { grid-template-columns:repeat(2,minmax(0,1fr)); } .asset-toolbar { align-items:stretch; } .asset-page-size { flex-basis:100px; } .asset-heading,.asset-row { grid-template-columns:minmax(94px,1fr) minmax(74px,.8fr) minmax(74px,.8fr); gap:6px; } .asset-row { padding:10px 2px; } .asset-icon { width:29px; height:29px; font-size:10px; } .asset-name { gap:7px; } .asset-amount { font-size:12px; } .footer-inner { align-items:flex-start; flex-direction:column; padding:16px 12px; } }
  </style>
</head>
<body>
<main>
  <header>
    <div class="brand">
      <div class="brand-mark" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17.5 8.5 12l4 4L21 7.5"/><path d="M15.5 7.5H21V13"/></svg></div>
      <div class="header-copy">
        <p class="header-kicker">Multi-agent trading terminal</p>
        <h1>Demo Trading Dashboard</h1>
        <p class="header-subtitle">Market insights, portfolio balances, and risk controls in one place.</p>
      </div>
    </div>
    <div class="header-meta">
      <span class="meta-label">Environment</span>
      <div class="badge" id="environmentBadge">Checking environment…</div>
    </div>
  </header>
  <div class="controls">
    <label for="apiTokenInput">Dashboard API token<input id="apiTokenInput" type="password" autocomplete="off" spellcheck="false"></label>
    <button class="primary" id="connectApiButton">Connect API</button>
    <button id="lockApiButton" disabled>Lock API</button>
  </div>
  <div class="controls">
    <label>Symbol<select id="symbol"><option>BTC/USDT</option><option>ETH/USDT</option><option>BNB/USDT</option></select></label>
    <label>Timeframe<select id="timeframe"><option>1h</option><option>15m</option><option>4h</option><option>1d</option></select></label>
    <button class="primary" id="analyzeButton"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3v18h18"/><path d="m7 14 4-4 3 3 6-7"/></svg>Run Analysis &amp; Risk Check</button>
    <button id="dryRunButton"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 20 7v5c0 5-3.5 8-8 9-4.5-1-8-4-8-9V7l8-4Z"/><path d="M12 8v5m0 3h.01"/></svg>Dry Run Order</button>
    <label class="check"><input type="checkbox" id="dryRunToggle" checked> Dry run (default)</label>
    <label class="check"><input type="checkbox" id="confirmToggle"> I explicitly confirm a Testnet order</label>
    <button class="danger" id="executeButton"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 20 6v5c0 5-3.4 8.3-8 10-4.6-1.7-8-5-8-10V6l8-3Z"/><path d="m9 12 2 2 4-4"/></svg><span id="executeButtonLabel">Execute Demo Order</span></button>
  </div>
  <p class="warning">Every API request requires the configured bearer token. The token stays in page memory and is sent only in the Authorization header. Loopback binding is defense in depth, not authentication.</p>
  <p class="warning">Orders are disabled by default. A real order can only target Binance Spot Testnet and requires both ALLOW_TESTNET_EXECUTION=True and explicit confirmation.</p>
  <p class="status" id="statusLine" role="status">Ready. Run an analysis to populate the dashboard.</p>
  <section class="grid">
    <article class="panel span-4">
      <h2><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="5"/><path d="M16 5.5a5 5 0 0 1 0 9M6 8h4m-2-2v4M5 18h14M8 15v3m8-3v3"/></svg>Demo account balances</h2>
      <p class="subtle" id="balanceMessage" role="status">Loading testnet balances…</p>
      <div class="asset-toolbar">
        <label class="asset-search">Search currencies<input id="assetSearch" type="search" placeholder="Name or ticker" autocomplete="off"></label>
        <label class="asset-page-size">Per page<select id="assetPageSize"><option value="5">5</option><option value="10">10</option><option value="20">20</option></select></label>
      </div>
      <div id="balances"></div>
      <div class="asset-pagination" id="assetPagination" aria-live="polite"></div>
    </article>
    <article class="panel span-8">
      <h2><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3v18h18"/><path d="m7 14 4-4 3 3 6-7"/></svg>Market snapshot</h2>
      <p class="subtle" id="marketLabel">Choose a market and run analysis to load a snapshot.</p>
      <div class="metrics" id="marketMetrics"></div>
    </article>
    <article class="panel span-5">
      <h2><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 19V5m0 14h16"/><path d="m7 15 4-4 3 2 5-6"/><circle cx="19" cy="7" r="1"/></svg>Technical Analyst</h2>
      <div class="row"><span>Signal / trend</span><strong id="signal">—</strong></div>
      <div class="row"><span>Confidence</span><strong id="confidence">—</strong></div>
      <div class="row"><span>Rationale</span><span id="rationale">Run analysis to view.</span></div>
      <div class="row"><span>Risk levels</span><span id="riskLevels">—</span></div>
      <h3 class="subtle">Key observations</h3>
      <ul class="list" id="observations"></ul>
    </article>
    <article class="panel span-7">
      <h2><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 20 6v5c0 5-3.4 8.3-8 10-4.6-1.7-8-5-8-10V6l8-3Z"/><path d="m9 12 2 2 4-4"/></svg>Risk Manager</h2>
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
        <div class="autopilot-controls">
          <button class="primary" id="startAutopilotButton" disabled><svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7-11-7Z"/></svg>Start Autopilot</button>
          <button class="danger" id="stopAutopilotButton" disabled><svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1"/></svg>Stop Autopilot</button>
          <button id="generateReportButton"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 7v5h-5"/><path d="M4.9 9A7.5 7.5 0 0 1 18 6l2 6M4 17v-5h5"/><path d="M19.1 15A7.5 7.5 0 0 1 6 18l-2-6"/></svg>Generate Report Now / Refresh</button>
        </div>
      </div>
      <p class="subtle" id="autopilotHint">Starting the worker requires AUTOPILOT_ENABLED=True in .env and a dashboard restart.</p>
      <div class="metrics" id="reportMetrics"></div>
      <p class="subtle" id="portfolioReport"></p>
      <h3 class="subtle">Persistent autopilot events</h3>
      <div class="table-wrap">
        <table><thead><tr><th>Time (UTC)</th><th>Symbol / timeframe</th><th>Event</th><th>Signal / risk</th><th>Execution</th></tr></thead><tbody id="autopilotRows"><tr><td colspan="5" class="subtle">No persistent events yet.</td></tr></tbody></table>
      </div>
    </article>
  </section>
</main>
<footer>
  <div class="footer-inner">
    <span class="footer-mark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 17.5 8.5 12l4 4L21 7.5"/><path d="M15.5 7.5H21V13"/></svg>Multi-Agent Trader</span>
    <span>Demo dashboard · Market data and balances are for informational purposes.</span>
  </div>
</footer>
<dialog id="executionDialog" class="confirm-dialog" aria-labelledby="executionDialogTitle" aria-describedby="executionDialogDescription">
  <form method="dialog" class="dialog-content">
    <button class="dialog-close" type="submit" value="cancel" aria-label="Close dialog">×</button>
    <div class="dialog-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3 20 6v5c0 5-3.4 8.3-8 10-4.6-1.7-8-5-8-10V6l8-3Z"/><path d="M12 8v4m0 4h.01"/></svg></div>
    <p class="dialog-eyebrow" id="confirmationEyebrow">Testnet order confirmation</p>
    <h2 id="executionDialogTitle">Submit this demo order?</h2>
    <p class="dialog-copy" id="executionDialogDescription">This will submit the current approved order to Binance Spot Testnet. No live exchange order will be placed.</p>
    <div class="dialog-actions">
      <button type="submit" value="cancel">Cancel</button>
      <button class="primary" type="submit" value="confirm" id="confirmationSubmitButton">Submit testnet order</button>
    </div>
  </form>
</dialog>
<script>
const $ = id => document.getElementById(id);
let config = {allow_testnet_execution:false, use_testnet:true, autopilot_enabled:false, execution_available:false};
let apiToken = "";
let latest = null;
let balanceAssets = [];
let balancePage = 1;
function text(id, value) { $(id).textContent = value == null || value === "" ? "—" : String(value); }
function fmt(value, digits=6) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toLocaleString(undefined,{maximumFractionDigits:digits}) : "—";
}
function setButtonLoading(button, loading) {
  button.disabled = loading;
  button.classList.toggle("is-loading", loading);
  button.setAttribute("aria-busy", String(loading));
  const spinner = button.querySelector(".loading-spinner");
  if (loading && !spinner) {
    const indicator = document.createElement("span");
    indicator.className = "loading-spinner";
    indicator.setAttribute("aria-hidden", "true");
    button.prepend(indicator);
  } else if (!loading && spinner) {
    spinner.remove();
  }
}
function renderMetricSkeleton(parent, count) {
  parent.replaceChildren();
  for (let index = 0; index < count; index += 1) {
    const box = document.createElement("div");
    box.className = "metric";
    const label = document.createElement("span");
    label.className = "skeleton skeleton-line";
    label.style.width = `${52 + (index % 3) * 12}px`;
    const value = document.createElement("strong");
    value.className = "skeleton skeleton-line";
    value.style.width = `${70 + (index % 2) * 18}px`;
    value.style.height = "17px";
    box.append(label, value);
    parent.append(box);
  }
}
function setStatus(message, bad=false) {
  text("statusLine", message);
  $("statusLine").style.color = bad ? "var(--red)" : "var(--muted)";
}
async function request(path, body) {
  if (!apiToken) throw new Error("Enter the dashboard API token and connect first.");
  const headers = {Authorization:`Bearer ${apiToken}`};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const options = body === undefined
    ? {headers}
    : {method:"POST",headers,body:JSON.stringify(body)};
  const response = await fetch(path, options);
  const data = await response.json();
  if (response.status === 401) {
    lockDashboard();
    throw new Error("Dashboard API authentication failed. Re-enter the token.");
  }
  if (response.status === 503 && data.detail === "Dashboard API authentication is not configured.") {
    lockDashboard();
  }
  if (!response.ok) throw new Error(data.detail || "Request failed.");
  return data;
}
function lockDashboard() {
  apiToken = "";
  $("apiTokenInput").value = "";
  $("lockApiButton").disabled = true;
  config = {allow_testnet_execution:false, use_testnet:true, autopilot_enabled:false, execution_available:false};
  updateExecutionControls();
  $("startAutopilotButton").disabled = true;
  $("stopAutopilotButton").disabled = true;
  $("generateReportButton").disabled = true;
}
async function connectDashboard() {
  const input = $("apiTokenInput");
  apiToken = input.value.trim();
  input.value = "";
  if (!apiToken) {
    setStatus("Enter the dashboard API token to connect.",true);
    return;
  }
  $("lockApiButton").disabled = false;
  $("connectApiButton").disabled = true;
  try {
    await loadConfig();
    await Promise.all([refreshBalances(),refreshState(),refreshAutopilot()]);
    setStatus("Dashboard API connected.");
  } catch (error) {
    setStatus(error.message,true);
  } finally {
    $("connectApiButton").disabled = false;
  }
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
  balanceAssets = Array.isArray(data.assets) ? data.assets : [];
  renderBalanceList();
}
function renderBalanceSkeleton() {
  text("balanceMessage", "Loading demo balances…");
  const root = $("balances");
  root.replaceChildren();
  const list = document.createElement("div");
  list.className = "asset-list";
  const heading = document.createElement("div");
  heading.className = "asset-heading";
  for (const label of ["Asset","Free","Total"]) {
    const column = document.createElement("span");
    column.textContent = label;
    heading.append(column);
  }
  list.append(heading);
  for (let index = 0; index < 5; index += 1) {
    const row = document.createElement("div");
    row.className = "asset-row";
    const identity = document.createElement("div");
    identity.className = "asset-name";
    const icon = document.createElement("span");
    icon.className = "skeleton skeleton-circle";
    const labels = document.createElement("span");
    const ticker = document.createElement("span");
    ticker.className = "skeleton skeleton-line skeleton-name";
    const name = document.createElement("span");
    name.className = "skeleton skeleton-line skeleton-subtitle";
    labels.append(ticker, name);
    identity.append(icon, labels);
    row.append(identity);
    for (let amount = 0; amount < 2; amount += 1) {
      const value = document.createElement("span");
      value.className = "skeleton skeleton-number";
      row.append(value);
    }
    list.append(row);
  }
  root.append(list);
  $("assetPagination").replaceChildren();
}
function assetDisplayName(symbol) {
  return ({BTC:"Bitcoin",ETH:"Ethereum",BNB:"BNB",USDT:"Tether"})[symbol] || "Digital asset";
}
function renderBalanceList() {
  const root = $("balances");
  root.replaceChildren();
  const query = $("assetSearch").value.trim().toLowerCase();
  const filtered = balanceAssets.filter(asset => {
    const symbol = String(asset.asset || "—");
    return `${symbol} ${assetDisplayName(symbol)}`.toLowerCase().includes(query);
  });
  const pageSize = Number($("assetPageSize").value) || 5;
  const pageCount = Math.max(1, Math.ceil(filtered.length / pageSize));
  balancePage = Math.min(balancePage, pageCount);
  const firstIndex = (balancePage - 1) * pageSize;
  const pageAssets = filtered.slice(firstIndex, firstIndex + pageSize);
  const list = document.createElement("div");
  list.className = "asset-list";
  const heading = document.createElement("div");
  heading.className = "asset-heading";
  for (const label of ["Asset","Free","Total"]) {
    const column = document.createElement("span");
    column.textContent = label;
    heading.append(column);
  }
  list.append(heading);
  if (!pageAssets.length) {
    const empty = document.createElement("div");
    empty.className = "asset-empty";
    empty.textContent = query ? "No currencies match your search." : "No currencies to display.";
    list.append(empty);
  }
  for (const asset of pageAssets) {
    const symbol = String(asset.asset || "—");
    const row = document.createElement("div");
    row.className = "asset-row";
    const name = document.createElement("div");
    name.className = "asset-name";
    const badge = document.createElement("span");
    const ticker = symbol.toLowerCase();
    badge.className = `asset-icon ${["btc","eth","bnb","usdt"].includes(ticker) ? ticker : ""}`;
    badge.setAttribute("aria-hidden", "true");
    badge.textContent = symbol === "USDT" ? "₮" : symbol.slice(0, 1);
    const iconCodes = {BTC:"btc",ETH:"eth",BNB:"bnb",USDT:"usdt"};
    const iconCode = Object.prototype.hasOwnProperty.call(iconCodes, symbol) ? iconCodes[symbol] : "";
    if (iconCode) {
      const image = document.createElement("img");
      image.alt = "";
      image.loading = "lazy";
      image.decoding = "async";
      image.referrerPolicy = "no-referrer";
      image.addEventListener("load", () => badge.classList.add("has-image"), {once:true});
      image.addEventListener("error", () => image.remove(), {once:true});
      badge.append(image);
      image.src = `https://raw.githubusercontent.com/spothq/cryptocurrency-icons/master/32/color/${iconCode}.png`;
    }
    const labels = document.createElement("span");
    const tickerLabel = document.createElement("span");
    tickerLabel.className = "asset-symbol";
    tickerLabel.textContent = symbol;
    const fullName = document.createElement("span");
    fullName.className = "asset-fullname";
    fullName.textContent = assetDisplayName(symbol);
    labels.append(tickerLabel, fullName);
    name.append(badge, labels);
    row.append(name);
    for (const amount of [asset.free, asset.total]) {
      const value = document.createElement("strong");
      value.className = "asset-amount";
      value.textContent = fmt(amount, 8);
      row.append(value);
    }
    list.append(row);
  }
  root.append(list);
  const pagination = $("assetPagination");
  pagination.replaceChildren();
  const start = filtered.length ? firstIndex + 1 : 0;
  const end = Math.min(firstIndex + pageSize, filtered.length);
  const pageInfo = document.createElement("span");
  pageInfo.className = "asset-page-info";
  pageInfo.textContent = `${start}–${end} of ${filtered.length} · Page ${balancePage}/${pageCount}`;
  const previous = document.createElement("button");
  previous.type = "button";
  previous.textContent = "Previous";
  previous.setAttribute("aria-label", "Previous page of currencies");
  previous.disabled = balancePage <= 1;
  previous.addEventListener("click", () => {
    balancePage -= 1;
    renderBalanceList();
  });
  const next = document.createElement("button");
  next.type = "button";
  next.textContent = "Next";
  next.setAttribute("aria-label", "Next page of currencies");
  next.disabled = balancePage >= pageCount;
  next.addEventListener("click", () => {
    balancePage += 1;
    renderBalanceList();
  });
  pagination.append(pageInfo, previous, next);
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
  const managedRunning = status.dashboard_process_running === true;
  $("startAutopilotButton").disabled = !apiToken || !config.autopilot_enabled || !config.use_testnet || managedRunning;
  $("stopAutopilotButton").disabled = !apiToken || !managedRunning;
  text(
    "autopilotHint",
    !config.autopilot_enabled
      ? "To start from this dashboard, set AUTOPILOT_ENABLED=True in .env and restart the dashboard."
      : config.allow_testnet_execution
        ? "Autonomous Testnet orders are enabled by configuration; starting requires an extra confirmation."
        : "Analysis can run, but automatic orders remain disabled because ALLOW_TESTNET_EXECUTION=False."
  );
  const report = data.latest_report;
  const metrics = $("reportMetrics");
  metrics.replaceChildren();
  if (report) {
    const portfolio = report.testnet_portfolio || {};
    const balanceSummary = (portfolio.balances || [])
      .map(asset => `${asset.asset} ${fmt(asset.total,8)}`)
      .join(", ");
    for (const [label,value] of [
      ["Cycles (24h)",report.total_cycles],["LLM calls",report.llm_calls],
      ["Token-saved cycles",report.token_saved_cycles],["Demo buys",report.executed_demo_buys],
      ["Demo sells",report.executed_demo_sells],["Portfolio USDT",report.testnet_portfolio && report.testnet_portfolio.portfolio_value_quote]
    ]) metric(metrics,label,value);
    text("portfolioReport", `Report generated ${report.generated_at || "—"} · ${portfolio.reason || (balanceSummary ? "Balances: " + balanceSummary : "Portfolio balances unavailable.")}`);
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
  renderBalanceSkeleton();
  try { renderBalances(await request("/api/balances")); }
  catch (error) {
    text("balanceMessage", error.message);
    $("balances").replaceChildren();
    $("assetPagination").replaceChildren();
  }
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
  $("analyzeButton").disabled = !apiToken;
  $("dryRunButton").disabled = !apiToken;
  $("generateReportButton").disabled = !apiToken;
  $("confirmToggle").disabled = !apiToken || dry || !config.allow_testnet_execution;
  text("executeButtonLabel", dry ? "Execute Demo Order (Dry Run)" : "Execute Demo Order (Testnet)");
  $("executeButton").disabled = !apiToken || !config.execution_available || (!dry && (!config.allow_testnet_execution || !config.use_testnet));
}
async function runAnalysis() {
  setStatus("Fetching closed candles and running the agent pipeline…");
  setButtonLoading($("analyzeButton"), true);
  text("marketLabel", "Loading market snapshot…");
  renderMetricSkeleton($("marketMetrics"), 6);
  let analysisLoaded = false;
  try {
    const data = await request("/api/analyze",{symbol:$("symbol").value,timeframe:$("timeframe").value});
    renderLatest(data);
    analysisLoaded = true;
    await refreshState();
    await refreshAutopilot();
    await refreshBalances();
    setStatus("Analysis and risk check complete.");
  } catch (error) {
    if (!analysisLoaded) {
      text("marketLabel", "Market snapshot unavailable.");
      $("marketMetrics").replaceChildren();
    }
    setStatus(error.message,true);
  }
  finally { setButtonLoading($("analyzeButton"), false); }
}
async function dryRun() {
  setStatus("Validating approved sizing without submitting an order…");
  setButtonLoading($("dryRunButton"), true);
  try {
    const result = await request("/api/dry-run",{});
    await refreshState();
    await refreshAutopilot();
    setStatus(`${result.status}: ${(result.reasons || []).join(" ")}`);
  } catch (error) { setStatus(error.message,true); }
  finally { setButtonLoading($("dryRunButton"), false); }
}
function confirmAction(eyebrow, title, description, confirmLabel) {
  const dialog = $("executionDialog");
  text("confirmationEyebrow", eyebrow);
  text("executionDialogTitle", title);
  text("executionDialogDescription", description);
  text("confirmationSubmitButton", confirmLabel);
  dialog.returnValue = "";
  return new Promise(resolve => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "confirm"), {once:true});
    dialog.showModal();
  });
}
async function executeFromControl() {
  const dry = $("dryRunToggle").checked;
  const confirm = $("confirmToggle").checked;
  if (!dry && !confirm) {
    setStatus("Enable explicit Testnet order confirmation before continuing.",true);
    return;
  }
  if (!dry && !await confirmAction(
    "Testnet order confirmation",
    "Submit this demo order?",
    "This will submit the current approved order to Binance Spot Testnet. No live exchange order will be placed.",
    "Submit testnet order"
  )) {
    setStatus("Execution cancelled; no order was submitted.");
    return;
  }
  setStatus(dry ? "Running a no-order validation…" : "Submitting the explicitly confirmed Testnet order…");
  setButtonLoading($("executeButton"), true);
  try {
    const requestId = !dry
      ? (crypto.randomUUID ? crypto.randomUUID() : `manual-${Date.now()}-${Math.random().toString(16).slice(2)}`)
      : null;
    const result = await request("/api/execute",{
      dry_run:dry,
      confirm:!dry && confirm,
      request_id:requestId,
      analysis_run_id:dry ? null : latest?.analysis_run_id
    });
    await refreshState();
    await refreshAutopilot();
    if (result.status === "EXECUTED") await refreshBalances();
    setStatus(`${result.status}: ${(result.reasons || []).join(" ")}`,result.status === "FAILED");
  } catch (error) { setStatus(error.message,true); }
  finally {
    setButtonLoading($("executeButton"), false);
    updateExecutionControls();
  }
}
async function generateReport() {
  setButtonLoading($("generateReportButton"), true);
  setStatus("Generating the 24-hour report and refreshing Testnet portfolio…");
  try {
    await request("/api/autopilot/report",{});
    await refreshAutopilot();
    setStatus("Autopilot report generated and refreshed.");
  } catch (error) { setStatus(error.message,true); }
  finally { setButtonLoading($("generateReportButton"), false); }
}
async function startAutopilot() {
  if (!config.autopilot_enabled || !config.use_testnet) {
    setStatus("Enable AUTOPILOT_ENABLED and Binance Testnet mode before starting.",true);
    return;
  }
  const confirmExecution = config.allow_testnet_execution;
  if (confirmExecution && !await confirmAction(
    "Autopilot confirmation",
    "Start autonomous trading?",
    "The autopilot may submit automatic BUY/SELL orders to Binance Spot Testnet while it is running.",
    "Start autopilot"
  )) {
    setStatus("Autopilot start cancelled.");
    return;
  }
  setButtonLoading($("startAutopilotButton"), true);
  setStatus("Starting the autopilot worker…");
  try {
    const result = await request("/api/autopilot/start",{confirm_execution:confirmExecution});
    await refreshAutopilot();
    setStatus(result.message || "Autopilot worker started.");
  } catch (error) {
    setStatus(error.message,true);
  } finally {
    setButtonLoading($("startAutopilotButton"), false);
    await refreshAutopilot().catch(() => {});
  }
}
async function stopAutopilot() {
  if (!await confirmAction(
    "Stop autopilot",
    "Stop the managed worker?",
    "The dashboard-managed autopilot worker will stop. This does not cancel orders already submitted.",
    "Stop worker"
  )) return;
  setButtonLoading($("stopAutopilotButton"), true);
  setStatus("Stopping the autopilot worker…");
  try {
    const result = await request("/api/autopilot/stop",{});
    await refreshAutopilot();
    setStatus(result.stopped ? "Autopilot worker stopped." : "No dashboard-managed worker was running.");
  } catch (error) {
    setStatus(error.message,true);
  } finally {
    setButtonLoading($("stopAutopilotButton"), false);
    await refreshAutopilot().catch(() => {});
  }
}
$("analyzeButton").addEventListener("click",runAnalysis);
$("connectApiButton").addEventListener("click",connectDashboard);
$("lockApiButton").addEventListener("click",() => {
  lockDashboard();
  setStatus("Dashboard API locked.");
});
$("apiTokenInput").addEventListener("keydown",event => {
  if (event.key === "Enter") connectDashboard();
});
$("dryRunButton").addEventListener("click",dryRun);
$("executeButton").addEventListener("click",executeFromControl);
$("dryRunToggle").addEventListener("change",updateExecutionControls);
$("confirmToggle").addEventListener("change",updateExecutionControls);
$("generateReportButton").addEventListener("click",generateReport);
$("startAutopilotButton").addEventListener("click",startAutopilot);
$("stopAutopilotButton").addEventListener("click",stopAutopilot);
$("assetSearch").addEventListener("input",() => {
  balancePage = 1;
  renderBalanceList();
});
$("assetPageSize").addEventListener("change",() => {
  balancePage = 1;
  renderBalanceList();
});
updateExecutionControls();
setStatus("Enter the dashboard API token to connect.");
window.addEventListener("pagehide",() => {
  apiToken = "";
  $("apiTokenInput").value = "";
});
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    _validate_dashboard_startup_host(DASHBOARD_HOST)
    uvicorn.run(app, host=DASHBOARD_HOST, port=8000)
