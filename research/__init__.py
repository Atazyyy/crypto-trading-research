"""
Research module initialization
"""

from research.backtesting.engine import BacktestEngine, BacktestStats
from research.backtesting.metrics import PerformanceAnalyzer, PerformanceMetrics
from research.strategies.base import BaseStrategy, StrategyConfig, Signal, SignalType

__all__ = [
    "BacktestEngine", "BacktestStats",
    "PerformanceAnalyzer", "PerformanceMetrics",
    "BaseStrategy", "StrategyConfig", "Signal", "SignalType"
]
