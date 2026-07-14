"""
Base Strategy Class - Foundation for All Trading Strategies
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from core.logger import strategy_logger


class SignalType(Enum):
    """Trading signal types"""
    BUY = 1
    SELL = -1
    HOLD = 0
    STRONG_BUY = 2
    STRONG_SELL = -2


@dataclass
class Signal:
    """Trading signal container"""
    type: SignalType
    strength: float = 1.0  # 0.0 to 1.0
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    metadata: Optional[Dict] = None

    def to_int(self) -> int:
        """Convert to integer signal"""
        return self.type.value


@dataclass
class StrategyConfig:
    """Base strategy configuration"""
    name: str = "BaseStrategy"
    description: str = ""
    parameters: Dict[str, Any] = None

    # Risk management
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04
    max_position_size: float = 1.0

    # Trading constraints
    min_volume: float = 0.0
    max_spread_pct: float = 0.01

    def __post_init__(self):
        if self.parameters is None:
            self.parameters = {}


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.

    Subclasses must implement:
    - calculate_indicators()
    - generate_signals()
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        """
        Initialize strategy.

        Args:
            config: Strategy configuration
        """
        self.config = config or StrategyConfig()
        self.name = self.config.name
        self.parameters = self.config.parameters

        # State
        self.data: Optional[pd.DataFrame] = None
        self.positions: List[Signal] = []
        self.indicators_cache: Dict[str, pd.Series] = {}

        # Performance tracking
        self.total_signals = 0
        self.signal_history: List[Signal] = []

        strategy_logger.info(f"Strategy initialized: {self.name}")

    def set_data(self, df: pd.DataFrame) -> None:
        """
        Set market data for strategy.

        Args:
            df: DataFrame with OHLCV data
        """
        self.data = df.copy()
        self.indicators_cache = {}
        self._on_data_update()

    def _on_data_update(self) -> None:
        """Hook called when data is updated"""
        self.calculate_indicators()

    @abstractmethod
    def calculate_indicators(self) -> None:
        """
        Calculate strategy-specific indicators.
        Store results in self.indicators_cache.
        """
        pass

    @abstractmethod
    def generate_signals(self) -> pd.Series:
        """
        Generate trading signals.

        Returns:
            Series with signals (-2, -1, 0, 1, 2)
        """
        pass

    def get_latest_signal(self) -> Signal:
        """
        Get the most recent trading signal.

        Returns:
            Signal object
        """
        signals = self.generate_signals()
        if len(signals) == 0:
            return Signal(SignalType.HOLD)

        latest_signal_value = signals.iloc[-1]

        # Convert to SignalType
        if latest_signal_value == 2:
            signal_type = SignalType.STRONG_BUY
        elif latest_signal_value == 1:
            signal_type = SignalType.BUY
        elif latest_signal_value == -1:
            signal_type = SignalType.SELL
        elif latest_signal_value == -2:
            signal_type = SignalType.STRONG_SELL
        else:
            signal_type = SignalType.HOLD

        strength = abs(latest_signal_value) / 2.0 if latest_signal_value != 0 else 0.0

        return Signal(
            type=signal_type,
            strength=strength,
            price=self.data['close'].iloc[-1] if self.data is not None else None,
            metadata={'raw_signal': latest_signal_value}
        )

    def get_stop_loss(self, side: str, price: float) -> float:
        """
        Calculate stop loss price.

        Args:
            side: 'long' or 'short'
            price: Entry price

        Returns:
            Stop loss price
        """
        if side == 'long':
            return price * (1 - self.config.stop_loss_pct)
        else:
            return price * (1 + self.config.stop_loss_pct)

    def get_take_profit(self, side: str, price: float) -> float:
        """
        Calculate take profit price.

        Args:
            side: 'long' or 'short'
            price: Entry price

        Returns:
            Take profit price
        """
        if side == 'long':
            return price * (1 + self.config.take_profit_pct)
        else:
            return price * (1 - self.config.take_profit_pct)

    def validate_signal(
        self,
        signal: Signal,
        volume: Optional[float] = None,
        spread: Optional[float] = None
    ) -> bool:
        """
        Validate if a signal should be executed.

        Args:
            signal: Signal to validate
            volume: Current volume
            spread: Current spread

        Returns:
            True if signal is valid
        """
        # Check minimum volume
        if volume is not None and volume < self.config.min_volume:
            strategy_logger.debug(f"Signal rejected: volume {volume} below minimum")
            return False

        # Check maximum spread
        if spread is not None and spread > self.config.max_spread_pct:
            strategy_logger.debug(f"Signal rejected: spread {spread} too high")
            return False

        # Only trade on strong signals
        if signal.type == SignalType.HOLD:
            return False

        return True

    def update_parameters(self, **kwargs) -> None:
        """Update strategy parameters"""
        self.parameters.update(kwargs)
        strategy_logger.info(f"Parameters updated: {kwargs}")

        # Recalculate indicators with new parameters
        if self.data is not None:
            self.calculate_indicators()

    def get_indicator(self, name: str) -> Optional[pd.Series]:
        """Get cached indicator by name"""
        return self.indicators_cache.get(name)

    def add_indicator(self, name: str, values: pd.Series) -> None:
        """Add indicator to cache"""
        self.indicators_cache[name] = values

    def reset(self) -> None:
        """Reset strategy state"""
        self.positions = []
        self.signal_history = []
        self.total_signals = 0

    def get_info(self) -> Dict:
        """Get strategy information"""
        return {
            'name': self.name,
            'description': self.config.description,
            'parameters': self.parameters,
            'total_signals': self.total_signals,
            'indicator_count': len(self.indicators_cache)
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name})"


class CompositeStrategy(BaseStrategy):
    """
    Strategy that combines multiple strategies.
    """

    def __init__(
        self,
        strategies: List[BaseStrategy],
        combination_method: str = 'vote'  # 'vote', 'average', 'weighted'
    ):
        """
        Initialize composite strategy.

        Args:
            strategies: List of strategies to combine
            combination_method: How to combine signals
        """
        config = StrategyConfig(
            name="CompositeStrategy",
            description=f"Combines {len(strategies)} strategies"
        )
        super().__init__(config)

        self.strategies = strategies
        self.combination_method = combination_method

    def calculate_indicators(self) -> None:
        """Calculate indicators for all sub-strategies"""
        for strategy in self.strategies:
            if self.data is not None:
                strategy.set_data(self.data)

    def generate_signals(self) -> pd.Series:
        """Generate combined signals"""
        if not self.strategies:
            return pd.Series(0, index=self.data.index)

        # Get signals from all strategies
        all_signals = [s.generate_signals() for s in self.strategies]

        if self.combination_method == 'vote':
            # Majority voting
            combined = np.mean(all_signals, axis=0)
            # Round to nearest signal
            combined = np.round(combined).astype(int)

        elif self.combination_method == 'average':
            # Average (continuous) signals
            combined = np.mean(all_signals, axis=0)

        else:
            combined = np.mean(all_signals, axis=0)

        return pd.Series(combined, index=self.data.index)

    def get_strategy_weights(self) -> Dict[str, float]:
        """Get weights for each sub-strategy"""
        return {s.name: 1.0 / len(self.strategies) for s in self.strategies}
