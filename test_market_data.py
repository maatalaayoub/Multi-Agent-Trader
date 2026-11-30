"""Print a JSON snapshot of Binance market data."""

import json
import sys

from data.market_data import MarketDataError, get_market_snapshot


def main() -> int:
    try:
        snapshot = get_market_snapshot()
    except (MarketDataError, ValueError) as error:
        print(f"Market data request failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(snapshot, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
