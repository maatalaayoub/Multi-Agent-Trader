"""Verify dashboard controls gate and manage the autopilot worker."""

import io
import json
import logging
import tempfile
import threading
import unittest
import asyncio
from pathlib import Path
from unittest.mock import patch

from unit_test_support import isolate_test_environment

isolate_test_environment()

from fastapi import HTTPException

import dashboard_app


def _asgi_request(
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    server: tuple[str, int] = ("127.0.0.1", 8000),
    client: tuple[str, int] = ("127.0.0.1", 12345),
) -> tuple[int, list[tuple[bytes, bytes]], str]:
    async def invoke() -> tuple[int, list[tuple[bytes, bytes]], str]:
        messages = []
        request_sent = False

        async def receive():
            nonlocal request_sent
            if request_sent:
                return {"type": "http.disconnect"}
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            messages.append(message)

        request_headers = [
            (name.lower().encode("latin-1"), value.encode("latin-1"))
            for name, value in (headers or {}).items()
        ]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "root_path": "",
            "headers": request_headers,
            "client": client,
            "server": server,
            "state": {},
        }
        await dashboard_app.app(scope, receive, send)
        status = next(
            message["status"]
            for message in messages
            if message["type"] == "http.response.start"
        )
        response_headers = next(
            message["headers"]
            for message in messages
            if message["type"] == "http.response.start"
        )
        response_body = b"".join(
            message.get("body", b"")
            for message in messages
            if message["type"] == "http.response.body"
        ).decode("utf-8")
        return status, response_headers, response_body

    return asyncio.run(invoke())


class FakeProcess:
    pid = 12345

    def __init__(self) -> None:
        self.running = True

    def poll(self):
        return None if self.running else 0

    def terminate(self) -> None:
        self.running = False

    def wait(self, timeout=None) -> int:
        return 0

    def kill(self) -> None:
        self.running = False


class DashboardAutopilotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "autopilot_worker.log"
        self.log_path_patch = patch.object(
            dashboard_app, "AUTOPILOT_WORKER_LOG_PATH", self.log_path
        )
        self.log_path_patch.start()
        self.addCleanup(self.log_path_patch.stop)
        with dashboard_app.AUTOPILOT_PROCESS_LOCK:
            dashboard_app.AUTOPILOT_PROCESS = None
            dashboard_app._close_autopilot_log_locked()
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = None
        dashboard_app.CONSUMED_EXECUTION_REQUEST_IDS.clear()
        dashboard_app.CONSUMED_ANALYSIS_RUN_IDS.clear()

    def tearDown(self) -> None:
        with dashboard_app.AUTOPILOT_PROCESS_LOCK:
            dashboard_app.AUTOPILOT_PROCESS = None
            dashboard_app._close_autopilot_log_locked()
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = None
        dashboard_app.CONSUMED_EXECUTION_REQUEST_IDS.clear()
        dashboard_app.CONSUMED_ANALYSIS_RUN_IDS.clear()
        self.temp_dir.cleanup()

    def test_loopback_and_non_loopback_startup_hosts_are_distinguished(self) -> None:
        for host in ("127.0.0.1", "localhost", "::1", "[::1]"):
            with self.subTest(host=host):
                dashboard_app._validate_dashboard_startup_host(host)
        for host in ("0.0.0.0", "192.168.1.20", "example.com", ""):
            with self.subTest(host=host):
                with self.assertRaises(RuntimeError):
                    dashboard_app._validate_dashboard_startup_host(host)

    def test_asgi_middleware_rejects_non_loopback_server_scope(self) -> None:
        async def exercise(scope):
            response_status = None

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                nonlocal response_status
                if message["type"] == "http.response.start":
                    response_status = message["status"]

            async def downstream(inner_scope, inner_receive, inner_send):
                await inner_send(
                    {"type": "http.response.start", "status": 200, "headers": []}
                )
                await inner_send(
                    {"type": "http.response.body", "body": b"ok"}
                )

            middleware = dashboard_app.LoopbackOnlyMiddleware(downstream)
            await middleware(scope, receive, send)
            return response_status

        rejected = asyncio.run(
            exercise(
                {
                    "type": "http",
                    "server": ("0.0.0.0", 8000),
                    "client": ("127.0.0.1", 12345),
                }
            )
        )
        allowed = asyncio.run(
            exercise(
                {
                    "type": "http",
                    "server": ("127.0.0.1", 8000),
                    "client": ("127.0.0.1", 12345),
                }
            )
        )
        self.assertEqual(rejected, 403)
        self.assertEqual(allowed, 200)

    def test_api_rejects_unauthenticated_routes_before_execution_or_start(self) -> None:
        body = json.dumps(
            {
                "dry_run": False,
                "confirm": True,
                "request_id": "unauthenticated-request",
                "analysis_run_id": "a" * 32,
            }
        ).encode("utf-8")
        with (
            patch.object(dashboard_app, "DASHBOARD_API_TOKEN", "test-token"),
            patch.object(dashboard_app, "AUTOPILOT_ENABLED", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(dashboard_app.subprocess, "Popen") as popen,
            patch.object(dashboard_app, "execute_demo_order") as execute,
        ):
            requests = (
                _asgi_request("/api/state"),
                _asgi_request(
                    "/api/execute",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=body,
                ),
                _asgi_request(
                    "/api/autopilot/start",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=b"{}",
                ),
            )

        self.assertEqual([response[0] for response in requests], [401, 401, 401])
        popen.assert_not_called()
        execute.assert_not_called()

    def test_valid_bearer_token_allows_authenticated_api_request(self) -> None:
        token = "test-dashboard-token"
        with patch.object(dashboard_app, "DASHBOARD_API_TOKEN", token):
            status, _, body = _asgi_request(
                "/api/config",
                headers={"Authorization": f"Bearer {token}"},
            )

        self.assertEqual(status, 200)
        self.assertIn("use_testnet", json.loads(body))

    def test_missing_token_configuration_fails_closed(self) -> None:
        with (
            patch.object(dashboard_app, "DASHBOARD_API_TOKEN", ""),
            patch.object(dashboard_app, "AUTOPILOT_ENABLED", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(dashboard_app.subprocess, "Popen") as popen,
            patch.object(dashboard_app, "execute_demo_order") as execute,
        ):
            responses = (
                _asgi_request(
                    "/api/config",
                    headers={"Authorization": "Bearer supplied-token"},
                ),
                _asgi_request(
                    "/api/execute",
                    method="POST",
                    headers={
                        "Authorization": "Bearer supplied-token",
                        "Content-Type": "application/json",
                    },
                    body=b'{"dry_run":false,"confirm":true}',
                ),
                _asgi_request(
                    "/api/autopilot/start",
                    method="POST",
                    headers={
                        "Authorization": "Bearer supplied-token",
                        "Content-Type": "application/json",
                    },
                    body=b"{}",
                ),
            )

        self.assertEqual([response[0] for response in responses], [503, 503, 503])
        self.assertTrue(all("supplied-token" not in response[2] for response in responses))
        popen.assert_not_called()
        execute.assert_not_called()

    def test_forwarded_proxy_headers_do_not_bypass_api_authentication(self) -> None:
        with (
            patch.object(dashboard_app, "DASHBOARD_API_TOKEN", "configured-token"),
            patch.object(dashboard_app, "AUTOPILOT_ENABLED", True),
            patch.object(dashboard_app.subprocess, "Popen") as popen,
        ):
            status, _, _ = _asgi_request(
                "/api/autopilot/start",
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "X-Forwarded-For": "127.0.0.1",
                    "X-Forwarded-Host": "localhost",
                    "X-Forwarded-Proto": "https",
                    "X-Real-IP": "127.0.0.1",
                },
                body=b"{}",
                server=("127.0.0.1", 8000),
                client=("203.0.113.8", 54321),
            )

        self.assertEqual(status, 401)
        popen.assert_not_called()

    def test_api_responses_and_captured_logs_never_include_token(self) -> None:
        token = "test-dashboard-secret"
        captured_logs = io.StringIO()
        handler = logging.StreamHandler(captured_logs)
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            with patch.object(dashboard_app, "DASHBOARD_API_TOKEN", token):
                valid_response = _asgi_request(
                    "/api/config",
                    headers={"Authorization": f"Bearer {token}"},
                )
                invalid_response = _asgi_request(
                    "/api/state",
                    headers={"Authorization": "Bearer wrong-token"},
                )
                dashboard_html = dashboard_app.dashboard()
        finally:
            root_logger.removeHandler(handler)
            handler.close()

        response_text = (
            valid_response[2]
            + str(valid_response[1])
            + invalid_response[2]
            + str(invalid_response[1])
            + dashboard_html
        )
        self.assertNotIn(token, response_text)
        self.assertNotIn(token, captured_logs.getvalue())

    def test_confirmed_execution_replay_returns_conflict_without_resubmission(self) -> None:
        analysis_run_id = "a" * 32
        latest = {
            "analysis_run_id": analysis_run_id,
            "risk_decision": {
                "symbol": "BTC/USDT",
                "approved": True,
                "decision": "APPROVED",
            },
            "market_snapshot": {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "last_close_price": 100.0,
            },
        }
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = latest

        result = {
            "status": "EXECUTED",
            "order_id": "mock-order",
            "amount": 0.001,
            "reasons": ["Mock order only."],
        }
        with (
            patch.object(dashboard_app, "USE_TESTNET", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(dashboard_app, "execute_demo_order", return_value=result) as execute,
        ):
            first = dashboard_app.execute_order(
                dashboard_app.ExecutionRequest(
                    dry_run=False,
                    confirm=True,
                    request_id="test-request-0001",
                    analysis_run_id=analysis_run_id,
                )
            )
            with self.assertRaises(HTTPException) as raised:
                dashboard_app.execute_order(
                    dashboard_app.ExecutionRequest(
                        dry_run=False,
                        confirm=True,
                        request_id="test-request-0001",
                        analysis_run_id=analysis_run_id,
                    )
                )
            with self.assertRaises(HTTPException) as run_reused:
                dashboard_app.execute_order(
                    dashboard_app.ExecutionRequest(
                        dry_run=False,
                        confirm=True,
                        request_id="test-request-0003",
                        analysis_run_id=analysis_run_id,
                    )
                )

        execute.assert_called_once()
        self.assertEqual(first["order_id"], "mock-order")
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(run_reused.exception.status_code, 409)

    def test_concurrent_duplicate_execution_is_rejected_before_second_dispatch(self) -> None:
        analysis_run_id = "e" * 32
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = {
                "analysis_run_id": analysis_run_id,
                "risk_decision": {"approved": True, "decision": "APPROVED"},
                "market_snapshot": {"symbol": "BTC/USDT", "timeframe": "1h"},
            }
        request = dashboard_app.ExecutionRequest(
            dry_run=False,
            confirm=True,
            request_id="concurrent-request-01",
            analysis_run_id=analysis_run_id,
        )
        entered_executor = threading.Event()
        release_executor = threading.Event()
        results = []
        errors = []

        def fake_executor(*args, **kwargs):
            entered_executor.set()
            if not release_executor.wait(timeout=3):
                raise AssertionError("Test did not release the mocked executor.")
            return {"status": "EXECUTED", "order_id": "mock-only", "reasons": []}

        def invoke_first_request() -> None:
            try:
                results.append(dashboard_app.execute_order(request))
            except BaseException as error:
                errors.append(error)

        with (
            patch.object(dashboard_app, "USE_TESTNET", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(dashboard_app, "execute_demo_order", side_effect=fake_executor) as execute,
        ):
            worker = threading.Thread(target=invoke_first_request)
            worker.start()
            try:
                self.assertTrue(entered_executor.wait(timeout=2))
                with self.assertRaises(HTTPException) as raised:
                    dashboard_app.execute_order(request)
                self.assertEqual(raised.exception.status_code, 409)
            finally:
                release_executor.set()
                worker.join(timeout=3)

        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 1)
        execute.assert_called_once()

    def test_dry_run_does_not_require_ids_and_remains_no_order(self) -> None:
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = {
                "risk_decision": {"approved": False, "decision": "HOLD"},
                "market_snapshot": {"symbol": "BTC/USDT", "timeframe": "1h"},
            }
        dry_run_result = {"status": "DRY_RUN", "order_id": None, "reasons": []}
        with patch.object(
            dashboard_app,
            "execute_demo_order",
            return_value=dry_run_result,
        ) as execute:
            response = dashboard_app.execute_order(
                dashboard_app.ExecutionRequest(dry_run=True)
            )

        self.assertEqual(response["status"], "DRY_RUN")
        execute.assert_called_once()
        self.assertTrue(execute.call_args.kwargs["dry_run"])

    def test_manual_execution_still_requires_testnet_opt_in_and_confirmation(self) -> None:
        analysis_run_id = "f" * 32
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = {
                "analysis_run_id": analysis_run_id,
                "risk_decision": {"approved": True, "decision": "APPROVED"},
                "market_snapshot": {"symbol": "BTC/USDT", "timeframe": "1h"},
            }
        cases = (
            (False, True, True, 403),
            (True, False, True, 403),
            (True, True, False, 400),
        )
        with patch.object(dashboard_app, "execute_demo_order") as execute:
            for index, (use_testnet, allow_execution, confirm, status) in enumerate(cases):
                with self.subTest(
                    use_testnet=use_testnet,
                    allow_execution=allow_execution,
                    confirm=confirm,
                ):
                    with (
                        patch.object(dashboard_app, "USE_TESTNET", use_testnet),
                        patch.object(
                            dashboard_app,
                            "ALLOW_TESTNET_EXECUTION",
                            allow_execution,
                        ),
                        self.assertRaises(HTTPException) as raised,
                    ):
                        dashboard_app.execute_order(
                            dashboard_app.ExecutionRequest(
                                dry_run=False,
                                confirm=confirm,
                                request_id=f"manual-gate-request-{index:02d}",
                                analysis_run_id=analysis_run_id,
                            )
                        )
                    self.assertEqual(raised.exception.status_code, status)

        execute.assert_not_called()

    def test_missing_and_malformed_execution_ids_never_call_executor(self) -> None:
        analysis_run_id = "b" * 32
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = {
                "analysis_run_id": analysis_run_id,
                "risk_decision": {"approved": True, "decision": "APPROVED"},
                "market_snapshot": {"symbol": "BTC/USDT", "timeframe": "1h"},
            }

        with (
            patch.object(dashboard_app, "USE_TESTNET", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(dashboard_app, "execute_demo_order") as execute,
        ):
            invalid_requests = (
                dashboard_app.ExecutionRequest(
                    dry_run=False,
                    confirm=True,
                    analysis_run_id=analysis_run_id,
                ),
                dashboard_app.ExecutionRequest(
                    dry_run=False,
                    confirm=True,
                    request_id="bad id!",
                    analysis_run_id=analysis_run_id,
                ),
                dashboard_app.ExecutionRequest(
                    dry_run=False,
                    confirm=True,
                    request_id="test-request-missing-run",
                ),
            )
            for request in invalid_requests:
                with self.subTest(request=request):
                    with self.assertRaises(HTTPException):
                        dashboard_app.execute_order(request)

        execute.assert_not_called()

    def test_stale_analysis_run_is_rejected_before_executor_call(self) -> None:
        with dashboard_app.STATE_LOCK:
            dashboard_app.LATEST_RUN = {
                "analysis_run_id": "c" * 32,
                "risk_decision": {"approved": True, "decision": "APPROVED"},
                "market_snapshot": {"symbol": "ETH/USDT", "timeframe": "1h"},
            }
        with (
            patch.object(dashboard_app, "USE_TESTNET", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(dashboard_app, "execute_demo_order") as execute,
        ):
            with self.assertRaises(HTTPException) as raised:
                dashboard_app.execute_order(
                    dashboard_app.ExecutionRequest(
                        dry_run=False,
                        confirm=True,
                        request_id="stale-request-0001",
                        analysis_run_id="d" * 32,
                    )
                )

        execute.assert_not_called()
        self.assertEqual(raised.exception.status_code, 409)

    def test_analysis_returns_server_issued_run_id(self) -> None:
        snapshot = {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "last_close_price": 100.0,
        }
        technical = {"signal": "BUY", "confidence": 90}
        risk = {"approved": True, "decision": "APPROVED"}
        with (
            patch.object(dashboard_app, "get_market_snapshot", return_value=snapshot),
            patch.object(dashboard_app, "analyze_market", return_value=technical),
            patch.object(dashboard_app, "evaluate_risk", return_value=risk),
        ):
            response = dashboard_app.run_analysis(
                dashboard_app.AnalysisRequest(symbol="BTC/USDT", timeframe="1h")
            )

        self.assertRegex(response["analysis_run_id"], r"^[0-9a-f]{32}$")
        with dashboard_app.STATE_LOCK:
            self.assertEqual(
                dashboard_app.LATEST_RUN["analysis_run_id"],
                response["analysis_run_id"],
            )

    def test_start_requires_autopilot_opt_in(self) -> None:
        with (
            patch.object(dashboard_app, "AUTOPILOT_ENABLED", False),
            patch.object(dashboard_app.subprocess, "Popen") as popen,
        ):
            with self.assertRaises(HTTPException) as raised:
                dashboard_app.start_autopilot_worker(
                    dashboard_app.AutopilotStartRequest()
                )

        self.assertEqual(raised.exception.status_code, 409)
        popen.assert_not_called()

    def test_dashboard_stays_on_localhost_and_rejects_non_testnet_start(self) -> None:
        self.assertEqual(dashboard_app.DASHBOARD_HOST, "127.0.0.1")
        with (
            patch.object(dashboard_app, "AUTOPILOT_ENABLED", True),
            patch.object(dashboard_app, "USE_TESTNET", False),
            patch.object(dashboard_app.subprocess, "Popen") as popen,
        ):
            with self.assertRaises(HTTPException) as raised:
                dashboard_app.start_autopilot_worker(
                    dashboard_app.AutopilotStartRequest()
                )

        self.assertEqual(raised.exception.status_code, 403)
        popen.assert_not_called()

    def test_execution_enabled_requires_confirmation_to_start(self) -> None:
        with (
            patch.object(dashboard_app, "AUTOPILOT_ENABLED", True),
            patch.object(dashboard_app, "USE_TESTNET", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(dashboard_app.subprocess, "Popen") as popen,
        ):
            with self.assertRaises(HTTPException) as raised:
                dashboard_app.start_autopilot_worker(
                    dashboard_app.AutopilotStartRequest()
                )

        self.assertEqual(raised.exception.status_code, 400)
        popen.assert_not_called()

    def test_dashboard_can_start_and_stop_managed_worker(self) -> None:
        process = FakeProcess()
        with (
            patch.object(dashboard_app, "AUTOPILOT_ENABLED", True),
            patch.object(dashboard_app, "USE_TESTNET", True),
            patch.object(dashboard_app, "ALLOW_TESTNET_EXECUTION", False),
            patch.object(
                dashboard_app.subprocess, "Popen", return_value=process
            ) as popen,
        ):
            started = dashboard_app.start_autopilot_worker(
                dashboard_app.AutopilotStartRequest()
            )
            self.assertTrue(dashboard_app._managed_autopilot_running())
            stopped = dashboard_app.stop_autopilot_worker()

        self.assertTrue(started["started"])
        self.assertEqual(started["status"], "STARTING")
        self.assertEqual(stopped["status"], "STOPPED")
        self.assertTrue(stopped["stopped"])
        popen.assert_called_once()
        self.assertTrue(self.log_path.exists())


if __name__ == "__main__":
    unittest.main()
