"""Exercise risk decisions with live analysis and local sample inputs."""

import json

from agents import analyze_market, evaluate_risk
from config import MIN_RISK_REWARD
from data.market_data import get_market_snapshot


def main() -> None:
    snapshot = get_market_snapshot()
    technical_analysis = analyze_market(snapshot)
    live_risk = evaluate_risk(
        technical_analysis,
        market_snapshot=snapshot,
        account_balance=1000.0,
    )

    sample_snapshot = {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "last_close_price": 100.0,
        "indicators": {"ATR_14": 2.0},
    }
    sample_hold = {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "signal": "HOLD",
        "confidence": 80,
        "risk_levels": {
            "suggested_entry": None,
            "stop_loss": None,
            "take_profit": None,
        },
    }
    hold_result = evaluate_risk(
        sample_hold, market_snapshot=sample_snapshot, account_balance=1000.0
    )

    sample_buy = {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "signal": "BUY",
        "confidence": 90,
        "risk_levels": {
            "suggested_entry": 100.0,
            "stop_loss": 98.0,
            "take_profit": 100.0 + 2.0 * MIN_RISK_REWARD,
        },
    }
    buy_result = evaluate_risk(
        sample_buy, market_snapshot=sample_snapshot, account_balance=1000.0
    )

    if hold_result["decision"] != "HOLD":
        raise AssertionError("The sample HOLD signal did not produce HOLD.")
    if buy_result["decision"] != "APPROVED":
        raise AssertionError("The deterministic sample BUY signal was not approved.")

    print(
        json.dumps(
            {
                "technical_analysis": technical_analysis,
                "live_analysis_risk": live_risk,
                "sample_hold_risk": hold_result,
                "sample_buy_risk": buy_result,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
