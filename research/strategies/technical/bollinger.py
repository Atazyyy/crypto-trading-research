"""
Bollinger Bands Strategy
Mean reversion and volatility breakout strategy
"""

import pandas as pd
import numpy as np
from typing import Optional

from research.strategies.base import BaseStrategy, StrategyConfig, SignalType


class BollingerBandsStrategy(BaseStrategy):
    """
    Bollinger Bands Strategy - Mean reversion with volatility.

    Uses Bollinger Bands to identify:
    - Oversold (price touches lower band) -> potential BUY
    - Overbought (price touches upper band) -> potential SELL
    - Breakouts (price exits bands with momentum)
    """

    def __init__(
        self,
        period: int = 20,
        std_dev: float = 2.0,
        strategy_type: str = 'reversal',  # 'reversal', 'breakout', 'both'
        confirmation_bars: int = 1,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.04
    ):
        """
        Initialize Bollinger Bands Strategy.

        Args:
            period: MA period for middle band
            std_dev: Standard deviations for bands
            strategy_type: 'reversal' (default), 'breakout', or 'both'
            confirmation_bars: Bars to confirm signal
        """
        config = StrategyConfig(
            name=f"BB_{period}_{std_dev}_{strategy_type}",
            description=f"Bollinger Bands Strategy ({period}, {std_dev}std, {strategy_type})",
            parameters={
                'period': period,
                'std_dev': std_dev,
                'strategy_type': strategy_type,
                'confirmation_bars': confirmation_bars
            },
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct
        )

        super().__init__(config)

        self.period = period
        self.std_dev = std_dev
        self.strategy_type = strategy_type
        self.confirmation_bars = confirmation_bars

    def calculate_indicators(self) -> None:
        """Calculate Bollinger Bands indicators"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        # Middle Band (SMA)
        middle = close.rolling(self.period).mean()
        self.add_indicator('bb_middle', middle)

        # Standard Deviation
        std = close.rolling(self.period).std()

        # Upper and Lower Bands
        upper = middle + (std * self.std_dev)
        lower = middle - (std * self.std_dev)

        self.add_indicator('bb_upper', upper)
        self.add_indicator('bb_lower', lower)

        # Band Width (volatility indicator)
        self.add_indicator('bb_width', (upper - lower) / middle * 100)

        # Band Position (where is price relative to bands)
        # 0 = at lower band, 100 = at upper band
        band_range = upper - lower
        position = ((close - lower) / band_range) * 100
        self.add_indicator('bb_position', position)

        # %B (Bollinger Percent)
        self.add_indicator('bb_percent', position / 100)

        # Price relative to bands
        self.add_indicator('price_vs_upper', (close - upper) / upper * 100)
        self.add_indicator('price_vs_lower', (close - lower) / lower * 100)

        # Touch indicators
        self.add_indicator('touch_upper', close >= upper)
        self.add_indicator('touch_lower', close <= lower)

        # Band squeeze (low volatility)
        bb_width_ma = self.get_indicator('bb_width')
        if bb_width_ma is not None:
            bb_width_sma = bb_width_ma.rolling(20).mean()
            self.add_indicator('bb_squeeze', bb_width_ma < bb_width_sma)

    def generate_signals(self) -> pd.Series:
        """Generate Bollinger Bands trading signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        close = df['close']
        upper = self.get_indicator('bb_upper')
        middle = self.get_indicator('bb_middle')
        lower = self.get_indicator('bb_lower')
        position = self.get_indicator('bb_position')
        touch_lower = self.get_indicator('touch_lower')
        touch_upper = self.get_indicator('touch_upper')

        if upper is None or middle is None or lower is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # === MEAN REVERSION SIGNALS ===
        if self.strategy_type in ['reversal', 'both']:
            # Price touches lower band -> potential reversal up
            # Need confirmation: price closes above lower band
            bounce_from_lower = (
                (close <= lower) &
                (close.shift(1) > lower.shift(1))
            )

            # Price touches upper band -> potential reversal down
            reject_upper = (
                (close >= upper) &
                (close.shift(1) < upper.shift(1))
            )

            # Strong signals with position confirmation
            if position is not None:
                signals[bounce_from_lower & (position < 0.1)] = SignalType.STRONG_BUY.value
                signals[reject_upper & (position > 0.9)] = SignalType.STRONG_SELL.value

            # Regular signals
            signals[bounce_from_lower] = SignalType.BUY.value
            signals[reject_upper] = SignalType.SELL.value

        # === BREAKOUT SIGNALS ===
        if self.strategy_type in ['breakout', 'both']:
            # Strong breakout above upper band
            breakout_up = (
                (close > upper) &
                (close.shift(1) <= upper.shift(1))
            )

            # Strong breakout below lower band
            breakout_down = (
                (close < lower) &
                (close.shift(1) >= lower.shift(1))
            )

            signals[breakout_up] = SignalType.BUY.value
            signals[breakout_down] = SignalType.SELL.value

            # Volume confirmation (optional enhancement)
            if 'volume' in df.columns:
                volume_ma = df['volume'].rolling(20).mean()
                high_volume = df['volume'] > volume_ma * 1.5

                signals[breakout_up & high_volume] = SignalType.STRONG_BUY.value
                signals[breakout_down & high_volume] = SignalType.STRONG_SELL.value

        # === BAND WIDTH SIGNALS ===
        # Squeeze (low volatility) often precedes big moves
        # But we don't know direction yet, so we just note it

        # === ADDITIONAL FILTERS ===
        # Don't signal right after opposite extreme
        # If price was just at upper band, lower probability of immediate BUY

        # Recent rejection from upper band -> no BUY yet
        if touch_upper is not None:
            recent_rejection = touch_upper.rolling(5).sum() > 0
            signals[(signals == SignalType.BUY.value) & recent_rejection] = 0

        # Recent support from lower band -> no SELL yet
        if touch_lower is not None:
            recent_support = touch_lower.rolling(5).sum() > 0
            signals[(signals == SignalType.SELL.value) & recent_support] = 0

        self.total_signals = len(signals[signals != 0])

        return signals

    def get_parameters_grid(self) -> dict:
        """Get parameter grid for optimization"""
        return {
            'period': [10, 15, 20, 30],
            'std_dev': [1.5, 2.0, 2.5, 3.0],
            'strategy_type': ['reversal', 'breakout', 'both'],
            'confirmation_bars': [1, 2, 3]
        }


class BollingerBandsRSIStrategy(BaseStrategy):
    """
    Bollinger Bands with RSI Confirmation.

    Combines BB signals with RSI confirmation for higher probability trades.
    """

    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0
    ):
        config = StrategyConfig(
            name=f"BB_RSI_{bb_period}_{rsi_period}",
            description="Bollinger Bands with RSI Confirmation",
            parameters={
                'bb_period': bb_period,
                'bb_std': bb_std,
                'rsi_period': rsi_period,
                'rsi_oversold': rsi_oversold,
                'rsi_overbought': rsi_overbought
            }
        )

        super().__init__(config)

        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought

    def calculate_indicators(self) -> None:
        """Calculate BB and RSI"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        # Bollinger Bands
        middle = close.rolling(self.bb_period).mean()
        std = close.rolling(self.bb_period).std()

        upper = middle + (std * self.bb_std)
        lower = middle - (std * self.bb_std)

        self.add_indicator('bb_upper', upper)
        self.add_indicator('bb_middle', middle)
        self.add_indicator('bb_lower', lower)

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.rolling(self.rsi_period).mean()
        avg_loss = loss.rolling(self.rsi_period).mean()

        for i in range(self.rsi_period, len(df)):
            avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (self.rsi_period - 1) + gain.iloc[i]) / self.rsi_period
            avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (self.rsi_period - 1) + loss.iloc[i]) / self.rsi_period

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        self.add_indicator('rsi', rsi)

    def generate_signals(self) -> pd.Series:
        """Generate BB+RSI signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        close = df['close']
        upper = self.get_indicator('bb_upper')
        lower = self.get_indicator('bb_lower')
        rsi = self.get_indicator('rsi')

        if upper is None or lower is None or rsi is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # Bounce from lower band + RSI oversold confirms
        bounce_lower = (close <= lower) & (close.shift(1) > lower.shift(1))
        rsi_oversold = rsi < self.rsi_oversold

        signals[bounce_lower & rsi_oversold] = SignalType.STRONG_BUY.value
        signals[bounce_lower] = SignalType.BUY.value

        # Rejection from upper band + RSI overbought confirms
        reject_upper = (close >= upper) & (close.shift(1) < upper.shift(1))
        rsi_overbought = rsi > self.rsi_overbought

        signals[reject_upper & rsi_overbought] = SignalType.STRONG_SELL.value
        signals[reject_upper] = SignalType.SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals


class BollingerBandWidthStrategy(BaseStrategy):
    """
    Bollinger Band Width Strategy - Volatility Squeeze.

    Focuses on the Band Width indicator to identify:
    - Squeeze (low volatility) -> potential breakout
    - Expansion (high volatility) -> trending
    """

    def __init__(
        self,
        period: int = 20,
        std_dev: float = 2.0,
        squeeze_threshold: float = 0.1
    ):
        config = StrategyConfig(
            name=f"BBWidth_{period}_{squeeze_threshold}",
            description="Bollinger Band Width Squeeze Strategy",
            parameters={
                'period': period,
                'std_dev': std_dev,
                'squeeze_threshold': squeeze_threshold
            }
        )

        super().__init__(config)

        self.period = period
        self.std_dev = std_dev
        self.squeeze_threshold = squeeze_threshold

    def calculate_indicators(self) -> None:
        """Calculate Band Width"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        middle = close.rolling(self.period).mean()
        std = close.rolling(self.period).std()

        upper = middle + (std * self.std_dev)
        lower = middle - (std * self.std_dev)

        # Band Width
        width = (upper - lower) / middle
        self.add_indicator('bb_width', width)

        # Width moving average
        width_ma = width.rolling(20).mean()
        self.add_indicator('bb_width_ma', width_ma)

        # Width percentile
        self.add_indicator('bb_width_percentile', width.rolling(100).apply(
            lambda x: (x[-1] < x).sum() / len(x) * 100, raw=True
        ))

        # Squeeze indicator
        self.add_indicator('bb_squeeze', width < width_ma * 0.8)

    def generate_signals(self) -> pd.Series:
        """Generate Band Width signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        close = df['close']
        width = self.get_indicator('bb_width')
        width_ma = self.get_indicator('bb_width_ma')
        squeeze = self.get_indicator('bb_squeeze')

        if width is None or width_ma is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # Squeeze ends (width starts expanding)
        squeeze_ends = (
            (width > width_ma) &
            (width.shift(1) <= width_ma.shift(1))
        )

        # Direction from price movement during squeeze
        # Price breaks out direction = trade direction
        price_breakout_up = close > close.shift(5)
        price_breakout_down = close < close.shift(5)

        signals[squeeze_ends & price_breakout_up] = SignalType.BUY.value
        signals[squeeze_ends & price_breakout_down] = SignalType.SELL.value

        # Strong breakout after prolonged squeeze
        if squeeze is not None:
            squeeze_duration = squeeze.rolling(20).sum()
            strong_squeeze = squeeze_duration > 10

            signals[strong_squeeze & squeeze_ends & price_breakout_up] = SignalType.STRONG_BUY.value
            signals[strong_squeeze & squeeze_ends & price_breakout_down] = SignalType.STRONG_SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals
