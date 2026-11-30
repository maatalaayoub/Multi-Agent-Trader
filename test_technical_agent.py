"""Print the validated technical analyst result as JSON."""

import json

from agents.technical_analyst import analyze_market


def main() -> None:
    result = analyze_market()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
