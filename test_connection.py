"""Check credentials and connectivity to Binance Spot Testnet."""

import os
import sys

import ccxt
from dotenv import load_dotenv


def main() -> int:
    """Fetch and display non-zero balances from the demo account."""
    load_dotenv()
    api_key = os.getenv("EXCHANGE_API_KEY", "").strip()
    secret_key = os.getenv("EXCHANGE_SECRET_KEY", "").strip()

    if not api_key or not secret_key:
        print(
            "Missing EXCHANGE_API_KEY or EXCHANGE_SECRET_KEY. "
            "Add your Binance Spot Testnet credentials to .env."
        )
        return 1

    exchange = ccxt.binance(
        {
            "apiKey": api_key,
            "secret": secret_key,
            "enableRateLimit": True,
        }
    )
    exchange.set_sandbox_mode(True)

    print("Connecting to Binance Spot Testnet...")
    try:
        balance = exchange.fetch_balance()
    except ccxt.AuthenticationError:
        print("Authentication failed. Check that your testnet API keys are valid.")
        return 1
    except ccxt.NetworkError:
        print("Network error while contacting Binance Spot Testnet. Try again later.")
        return 1
    except ccxt.ExchangeError:
        print("Binance rejected the request. Check your testnet account and key permissions.")
        return 1
    except ccxt.BaseError as error:
        # Avoid printing exchange exception text, which could contain request details.
        print(f"Exchange connection failed ({type(error).__name__}).")
        return 1

    print("Connected successfully to Binance Spot Testnet.")
    non_zero_balances = [
        (currency, amount)
        for currency, amount in (balance.get("total") or {}).items()
        if amount is not None and float(amount) != 0
    ]

    if non_zero_balances:
        print("Non-zero balances:")
        for currency, amount in non_zero_balances:
            print(f"  {currency}: {amount}")
    else:
        print("No non-zero balances found.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
