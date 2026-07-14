"""
Strategies module initialization
"""

from research.strategies.base import BaseStrategy, StrategyConfig, Signal, SignalType
from research.strategies.technical.ma_crossover import MACrossoverStrategy, TripleMAStrategy, GuppyStrategy
from research.strategies.technical.rsi import RSIStrategy, RSI_MA_Strategy, StochasticRSIStrategy
from research.strategies.technical.macd import MACDStrategy, MACD_HistogramStrategy, MACD_RSIStrategy
from research.strategies.technical.bollinger import BollingerBandsStrategy, BollingerBandsRSIStrategy

__all__ = [
    "BaseStrategy", "StrategyConfig", "Signal", "SignalType",
    "MACrossoverStrategy", "TripleMAStrategy", "GuppyStrategy",
    "RSIStrategy", "RSI_MA_Strategy", "StochasticRSIStrategy",
    "MACDStrategy", "MACD_HistogramStrategy", "MACD_RSIStrategy",
    "BollingerBandsStrategy", "BollingerBandsRSIStrategy"
]
