"""
Core module initialization
"""

from core.config import config, Config
from core.logger import setup_logging, get_logger
from core.constants import (
    OrderType, OrderSide, PositionSide, OrderStatus, TimeInForce,
    IndicatorType, StrategyType, StrategySignal,
    SUPPORTED_SYMBOLS, SUPPORTED_TIMEFRAMES, API_LIMITS,
    METRIC_DISPLAY_NAMES, BENCHMARKS, MODEL_TYPES,
    FEATURE_GROUPS, DEFAULT_FEATURES, RISK_LEVELS,
    MAX_POSITION_LIMITS, TRADING_COLORS, CHART_COLORS
)

__version__ = "1.0.0"

__all__ = [
    # Config
    "config", "Config",
    # Logging
    "setup_logging", "get_logger",
    # Constants - Enums
    "OrderType", "OrderSide", "PositionSide", "OrderStatus", "TimeInForce",
    "IndicatorType", "StrategyType", "StrategySignal",
    # Constants - Data
    "SUPPORTED_SYMBOLS", "SUPPORTED_TIMEFRAMES", "API_LIMITS",
    "METRIC_DISPLAY_NAMES", "BENCHMARKS", "MODEL_TYPES",
    "FEATURE_GROUPS", "DEFAULT_FEATURES", "RISK_LEVELS",
    "MAX_POSITION_LIMITS", "TRADING_COLORS", "CHART_COLORS"
]
