"""Verify dashboard controls gate and manage the autopilot worker."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unit_test_support import isolate_test_environment

isolate_test_environment()

from fastapi import HTTPException

import dashboard_app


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

    def tearDown(self) -> None:
        with dashboard_app.AUTOPILOT_PROCESS_LOCK:
            dashboard_app.AUTOPILOT_PROCESS = None
            dashboard_app._close_autopilot_log_locked()
        self.temp_dir.cleanup()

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
