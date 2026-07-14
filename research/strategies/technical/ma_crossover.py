"""
Moving Average Crossover Strategy
Classic trend-following strategy
"""

import pandas as pd
import numpy as np
from typing import Optional

from research.strategies.base import BaseStrategy, StrategyConfig, SignalType


class MACrossoverStrategy(BaseStrategy):
    """
    Moving Average Crossover Strategy.

    Generates signals based on crossover of fast and slow moving averages.
    - BUY: Fast MA crosses above Slow MA (bullish crossover)
    - SELL: Fast MA crosses below Slow MA (bearish crossover)
    """

    def __init__(
        self,
        fast_period: int = 10,
        slow_period: int = 50,
        ma_type: str = 'ema',  # 'sma', 'ema', 'wma'
        confirmation_bars: int = 1,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.04
    ):
        """
        Initialize MA Crossover Strategy.

        Args:
            fast_period: Fast MA period
            slow_period: Slow MA period
            ma_type: Type of moving average ('sma', 'ema', 'wma')
            confirmation_bars: Number of bars to confirm signal
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
        """
        config = StrategyConfig(
            name=f"MA_Crossover_{ma_type.upper()}_{fast_period}_{slow_period}",
            description=f"MA Crossover with {ma_type.upper()} ({fast_period}/{slow_period})",
            parameters={
                'fast_period': fast_period,
                'slow_period': slow_period,
                'ma_type': ma_type,
                'confirmation_bars': confirmation_bars
            },
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct
        )

        super().__init__(config)

        self.fast_period = fast_period
        self.slow_period = slow_period
        self.ma_type = ma_type
        self.confirmation_bars = confirmation_bars

    def calculate_indicators(self) -> None:
        """Calculate MA crossover indicators"""
        if self.data is None:
            return

        df = self.data

        # Calculate moving averages based on type
        if self.ma_type == 'sma':
            self.add_indicator('ma_fast', df['close'].rolling(self.fast_period).mean())
            self.add_indicator('ma_slow', df['close'].rolling(self.slow_period).mean())

        elif self.ma_type == 'ema':
            self.add_indicator(
                'ma_fast',
                df['close'].ewm(span=self.fast_period, adjust=False).mean()
            )
            self.add_indicator(
                'ma_slow',
                df['close'].ewm(span=self.slow_period, adjust=False).mean()
            )

        elif self.ma_type == 'wma':
            def weighted_ma(series, period):
                weights = np.arange(1, period + 1)
                return series.rolling(period).apply(
                    lambda x: np.dot(x, weights) / weights.sum(), raw=True
                )

            self.add_indicator('ma_fast', weighted_ma(df['close'], self.fast_period))
            self.add_indicator('ma_slow', weighted_ma(df['close'], self.slow_period))

        else:
            # Default to SMA
            self.add_indicator('ma_fast', df['close'].rolling(self.fast_period).mean())
            self.add_indicator('ma_slow', df['close'].rolling(self.slow_period).mean())

        # Calculate crossover signals
        ma_fast = self.get_indicator('ma_fast')
        ma_slow = self.get_indicator('ma_slow')

        if ma_fast is not None and ma_slow is not None:
            # Position relative to MAs
            self.add_indicator('price_vs_fast', df['close'] / ma_fast - 1)
            self.add_indicator('price_vs_slow', df['close'] / ma_slow - 1)
            self.add_indicator('ma_fast_vs_slow', ma_fast / ma_slow - 1)

    def generate_signals(self) -> pd.Series:
        """Generate MA crossover signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        ma_fast = self.get_indicator('ma_fast')
        ma_slow = self.get_indicator('ma_slow')

        if ma_fast is None or ma_slow is None:
            return pd.Series(0, index=df.index)

        # Calculate crossovers
        # Previous: ma_fast was below ma_slow
        # Current: ma_fast is above ma_slow
        bullish_cross = (
            (ma_fast > ma_slow) &
            (ma_fast.shift(1) <= ma_slow.shift(1))
        )

        # Previous: ma_fast was above ma_slow
        # Current: ma_fast is below ma_slow
        bearish_cross = (
            (ma_fast < ma_slow) &
            (ma_fast.shift(1) >= ma_slow.shift(1))
        )

        # Generate base signals
        signals = pd.Series(0, index=df.index)
        signals[bullish_cross] = SignalType.BUY.value
        signals[bearish_cross] = SignalType.SELL.value

        # Apply confirmation bars
        if self.confirmation_bars > 1:
            # Require N consecutive bars of the same direction
            for i in range(1, self.confirmation_bars):
                bullish_confirm = (ma_fast.shift(i) > ma_slow.shift(i))
                bearish_confirm = (ma_fast.shift(i) < ma_slow.shift(i))

                signals[(signals == SignalType.BUY.value) & ~bullish_confirm] = 0
                signals[(signals == SignalType.SELL.value) & ~bearish_confirm] = 0

        # Trend filter: only trade in direction of longer trend
        # Use price position relative to slow MA as trend filter
        price_vs_slow = self.get_indicator('price_vs_slow')
        if price_vs_slow is not None:
            # In uptrend (price above slow MA), only allow longs
            # In downtrend (price below slow MA), only allow shorts
            trend_filter = price_vs_slow > 0
            signals[(signals == SignalType.SELL.value) & trend_filter] = 0

            trend_filter = price_vs_slow < 0
            signals[(signals == SignalType.BUY.value) & trend_filter] = 0

        # Strength based on distance from crossover
        strength = pd.Series(1.0, index=df.index)

        # Update metadata
        self.total_signals = len(signals[signals != 0])

        return signals

    def get_parameters_grid(self) -> dict:
        """Get parameter grid for optimization"""
        return {
            'fast_period': [5, 10, 15, 20],
            'slow_period': [30, 50, 100, 200],
            'ma_type': ['sma', 'ema'],
            'confirmation_bars': [1, 2, 3]
        }


class TripleMAStrategy(BaseStrategy):
    """
    Triple Moving Average Strategy.

    Uses three moving averages for trend identification:
    - Fast MA for entry signals
    - Medium MA for confirmation
    - Slow MA for trend direction
    """

    def __init__(
        self,
        fast_period: int = 5,
        medium_period: int = 21,
        slow_period: int = 55,
        ma_type: str = 'ema'
    ):
        config = StrategyConfig(
            name=f"TripleMA_{ma_type.upper()}_{fast_period}_{medium_period}_{slow_period}",
            description="Triple Moving Average Strategy",
            parameters={
                'fast_period': fast_period,
                'medium_period': medium_period,
                'slow_period': slow_period,
                'ma_type': ma_type
            }
        )

        super().__init__(config)

        self.fast_period = fast_period
        self.medium_period = medium_period
        self.slow_period = slow_period
        self.ma_type = ma_type

    def calculate_indicators(self) -> None:
        """Calculate triple MA indicators"""
        if self.data is None:
            return

        df = self.data

        if self.ma_type == 'sma':
            rolling = lambda x, p: x.rolling(p).mean()
        else:
            rolling = lambda x, p: x.ewm(span=p, adjust=False).mean()

        self.add_indicator('ma_fast', rolling(df['close'], self.fast_period))
        self.add_indicator('ma_medium', rolling(df['close'], self.medium_period))
        self.add_indicator('ma_slow', rolling(df['close'], self.slow_period))

    def generate_signals(self) -> pd.Series:
        """Generate triple MA signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        ma_fast = self.get_indicator('ma_fast')
        ma_medium = self.get_indicator('ma_medium')
        ma_slow = self.get_indicator('ma_slow')

        if ma_fast is None or ma_medium is None or ma_slow is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # Uptrend: Fast > Medium > Slow
        uptrend = (ma_fast > ma_medium) & (ma_medium > ma_slow)

        # Downtrend: Fast < Medium < Slow
        downtrend = (ma_fast < ma_medium) & (ma_medium < ma_slow)

        # Bullish: Fast crosses above Medium
        bullish_cross = (ma_fast > ma_medium) & (ma_fast.shift(1) <= ma_medium.shift(1))

        # Bearish: Fast crosses below Medium
        bearish_cross = (ma_fast < ma_medium) & (ma_fast.shift(1) >= ma_medium.shift(1))

        # Strong buy: Bullish cross + uptrend
        signals[bullish_cross & uptrend] = SignalType.BUY.value

        # Strong sell: Bearish cross + downtrend
        signals[bearish_cross & downtrend] = SignalType.SELL.value

        # Regular signals (no trend filter)
        signals[bullish_cross & ~uptrend] = SignalType.BUY.value
        signals[bearish_cross & ~downtrend] = SignalType.SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals


class GuppyStrategy(BaseStrategy):
    """
    Guppy Multiple Moving Average (GMMA) Strategy.

    Uses 12 EMAs (6 short-term, 6 long-term) to identify:
    - Trend changes
    - Trend strength
    - Trend consolidation
    """

    def __init__(
        self,
        short_periods: list = None,
        long_periods: list = None,
        correlation_threshold: float = 0.9
    ):
        if short_periods is None:
            short_periods = [3, 5, 8, 10, 12, 15]
        if long_periods is None:
            long_periods = [30, 35, 40, 45, 50, 60]

        config = StrategyConfig(
            name="GuppyGMMA",
            description="Guppy Multiple Moving Average Strategy",
            parameters={
                'short_periods': short_periods,
                'long_periods': long_periods,
                'correlation_threshold': correlation_threshold
            }
        )

        super().__init__(config)

        self.short_periods = short_periods
        self.long_periods = long_periods
        self.correlation_threshold = correlation_threshold

    def calculate_indicators(self) -> None:
        """Calculate Guppy indicators"""
        if self.data is None:
            return

        df = self.data

        # Calculate short-term EMAs
        for period in self.short_periods:
            self.add_indicator(
                f'ema_short_{period}',
                df['close'].ewm(span=period, adjust=False).mean()
            )

        # Calculate long-term EMAs
        for period in self.long_periods:
            self.add_indicator(
                f'ema_long_{period}',
                df['close'].ewm(span=period, adjust=False).mean()
            )

        # Calculate average of each group
        short_cols = [f'ema_short_{p}' for p in self.short_periods]
        long_cols = [f'ema_long_{p}' for p in self.long_periods]

        short_avg = pd.concat([self.get_indicator(c) for c in short_cols], axis=1).mean(axis=1)
        long_avg = pd.concat([self.get_indicator(c) for c in long_cols], axis=1).mean(axis=1)

        self.add_indicator('guppy_short_avg', short_avg)
        self.add_indicator('guppy_long_avg', long_avg)

        # Group separation indicator
        self.add_indicator('guppy_separation', (short_avg / long_avg - 1) * 100)

    def generate_signals(self) -> pd.Series:
        """Generate Guppy signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        short_avg = self.get_indicator('guppy_short_avg')
        long_avg = self.get_indicator('guppy_long_avg')
        separation = self.get_indicator('guppy_separation')

        if short_avg is None or long_avg is None or separation is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # Strong buy: Short crosses above long with expanding separation
        strong_buy = (
            (short_avg > long_avg) &
            (short_avg.shift(1) <= long_avg.shift(1)) &
            (separation > separation.shift(1))
        )

        # Strong sell: Short crosses below long with expanding separation
        strong_sell = (
            (short_avg < long_avg) &
            (short_avg.shift(1) >= long_avg.shift(1)) &
            (separation < separation.shift(1))
        )

        # Moderate signals
        moderate_buy = (
            (short_avg > long_avg) &
            (short_avg.shift(1) <= long_avg.shift(1))
        )

        moderate_sell = (
            (short_avg < long_avg) &
            (short_avg.shift(1) >= long_avg.shift(1))
        )

        signals[strong_buy] = SignalType.STRONG_BUY.value
        signals[moderate_buy] = SignalType.BUY.value
        signals[moderate_sell] = SignalType.SELL.value
        signals[strong_sell] = SignalType.STRONG_SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals
