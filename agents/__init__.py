"""Analysis agents for the demo trading project."""

from .technical_analyst import analyze_market
from .risk_manager import evaluate_risk

try:
    from .execution_agent import execute_demo_order
except ImportError:
    execute_demo_order = None

__all__ = ["analyze_market", "evaluate_risk", "execute_demo_order"]
