"""Offline tests for LLM request handling and technical analyst validation."""

import json
import unittest
from unittest.mock import Mock, patch

import requests

from unit_test_support import isolate_test_environment

isolate_test_environment()

import agents.technical_analyst as technical_analyst


SNAPSHOT = {
    "symbol": "BTC/USDT",
    "timeframe": "1h",
    "last_closed_timestamp": "2025-01-01T01:00:00Z",
    "last_close_price": 100.0,
    "indicators": {"RSI_14": 51.0, "ATR_14": 2.0},
    "support_resistance": {"support": 97.0, "resistance": 103.0},
    "recent_candles": [],
}


def _analysis_response() -> dict:
    return {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "trend": "sideways",
        "signal": "HOLD",
        "confidence": 72,
        "key_observations": ["RSI_14 is 51."],
        "risk_levels": {
            "suggested_entry": None,
            "stop_loss": None,
            "take_profit": None,
        },
        "rationale": "The supplied indicators do not support a directional signal.",
    }


def _http_response(status_code: int, content: str = "") -> Mock:
    response = Mock()
    response.status_code = status_code
    response.text = "mock response"
    response.json.return_value = {
        "choices": [
            {
                "message": {"content": content},
                "finish_reason": "stop",
            }
        ]
    }
    return response


class TechnicalAnalystTests(unittest.TestCase):
    def test_valid_mocked_response_is_returned_as_structured_analysis(self) -> None:
        response = _http_response(200, json.dumps(_analysis_response()))
        with (
            patch.object(technical_analyst, "LLM_API_KEY", "unit-test-key"),
            patch.object(technical_analyst.requests, "post", return_value=response) as post,
        ):
            result = technical_analyst.analyze_market(SNAPSHOT)

        self.assertEqual(result["signal"], "HOLD")
        self.assertEqual(result["confidence"], 72)
        self.assertIsNone(result["risk_levels"]["suggested_entry"])
        self.assertEqual(post.call_count, 1)
        self.assertIn("unit-test-key", post.call_args.kwargs["headers"]["Authorization"])

    def test_unsupported_response_format_retries_without_that_option(self) -> None:
        unsupported = _http_response(400)
        valid = _http_response(200, json.dumps(_analysis_response()))
        with (
            patch.object(technical_analyst, "LLM_API_KEY", "unit-test-key"),
            patch.object(
                technical_analyst.requests,
                "post",
                side_effect=[unsupported, valid],
            ) as post,
        ):
            result = technical_analyst.analyze_market(SNAPSHOT)

        self.assertEqual(result["signal"], "HOLD")
        self.assertEqual(post.call_count, 2)
        self.assertIn("response_format", post.call_args_list[0].kwargs["json"])
        self.assertNotIn("response_format", post.call_args_list[1].kwargs["json"])

    def test_missing_api_key_returns_hold_without_http_request(self) -> None:
        with (
            patch.object(technical_analyst, "LLM_API_KEY", ""),
            patch.object(technical_analyst.requests, "post") as post,
        ):
            result = technical_analyst.analyze_market(SNAPSHOT)

        self.assertEqual(result["signal"], "HOLD")
        self.assertIn("not configured", result["rationale"])
        post.assert_not_called()

    def test_http_failure_returns_fallback_without_leaking_test_key(self) -> None:
        with (
            patch.object(technical_analyst, "LLM_API_KEY", "unit-test-key"),
            patch.object(
                technical_analyst.requests,
                "post",
                side_effect=requests.Timeout("mock timeout"),
            ),
        ):
            result = technical_analyst.analyze_market(SNAPSHOT)

        self.assertEqual(result["signal"], "HOLD")
        self.assertIn("Timeout", result["rationale"])
        self.assertNotIn("unit-test-key", json.dumps(result))

    def test_invalid_response_json_returns_conservative_hold(self) -> None:
        response = _http_response(200, "not json")
        with (
            patch.object(technical_analyst, "LLM_API_KEY", "unit-test-key"),
            patch.object(technical_analyst.requests, "post", return_value=response),
        ):
            result = technical_analyst.analyze_market(SNAPSHOT)

        self.assertEqual(result["signal"], "HOLD")
        self.assertGreaterEqual(result["confidence"], 0)
        self.assertEqual(result["risk_levels"]["take_profit"], None)


if __name__ == "__main__":
    unittest.main()
