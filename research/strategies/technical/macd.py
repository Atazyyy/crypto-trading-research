"""
MACD (Moving Average Convergence Divergence) Strategy
"""

import pandas as pd
import numpy as np
from typing import Optional

from research.strategies.base import BaseStrategy, StrategyConfig, SignalType


class MACDStrategy(BaseStrategy):
    """
    MACD Strategy - Trend-following momentum indicator.

    Uses MACD crossovers and histogram analysis:
    - BUY: MACD line crosses above signal line
    - SELL: MACD line crosses below signal line
    """

    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        use_histogram: bool = True,
        use_divergence: bool = True,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.04
    ):
        """
        Initialize MACD Strategy.

        Args:
            fast_period: Fast EMA period
            slow_period: Slow EMA period
            signal_period: Signal line period
            use_histogram: Use histogram for additional signals
            use_divergence: Use MACD divergence
        """
        config = StrategyConfig(
            name=f"MACD_{fast_period}_{slow_period}_{signal_period}",
            description=f"MACD Strategy ({fast_period}/{slow_period}/{signal_period})",
            parameters={
                'fast_period': fast_period,
                'slow_period': slow_period,
                'signal_period': signal_period,
                'use_histogram': use_histogram,
                'use_divergence': use_divergence
            },
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct
        )

        super().__init__(config)

        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.use_histogram = use_histogram
        self.use_divergence = use_divergence

    def calculate_indicators(self) -> None:
        """Calculate MACD indicators"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        # Calculate EMAs
        ema_fast = close.ewm(span=self.fast_period, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_period, adjust=False).mean()

        # MACD Line
        macd_line = ema_fast - ema_slow
        self.add_indicator('macd', macd_line)

        # Signal Line
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()
        self.add_indicator('macd_signal', signal_line)

        # MACD Histogram
        histogram = macd_line - signal_line
        self.add_indicator('macd_histogram', histogram)

        # Normalized histogram (as percentage of price)
        self.add_indicator('macd_hist_pct', histogram / close * 100)

        # Histogram momentum
        self.add_indicator('hist_momentum', histogram - histogram.shift(3))

        # MACD crossover signals
        self.add_indicator('macd_above_signal', macd_line > signal_line)

        # Zero line crossover
        self.add_indicator('macd_above_zero', macd_line > 0)

        # Calculate divergence
        if self.use_divergence:
            self._calculate_divergence(close, macd_line)

    def _calculate_divergence(self, close: pd.Series, macd: pd.Series) -> None:
        """Calculate MACD divergence"""
        # Bullish divergence: Price makes lower low, MACD makes higher low
        price_lower_low = close < close.shift(10)
        macd_higher_low = macd > macd.shift(10)

        bullish_div = price_lower_low & macd_higher_low

        # Bearish divergence: Price makes higher high, MACD makes lower high
        price_higher_high = close > close.shift(10)
        macd_lower_high = macd < macd.shift(10)

        bearish_div = price_higher_high & macd_lower_high

        self.add_indicator('bullish_divergence', bullish_div)
        self.add_indicator('bearish_divergence', bearish_div)

    def generate_signals(self) -> pd.Series:
        """Generate MACD trading signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        macd = self.get_indicator('macd')
        signal = self.get_indicator('macd_signal')
        histogram = self.get_indicator('macd_histogram')
        hist_momentum = self.get_indicator('hist_momentum')

        if macd is None or signal is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # === MACD Crossover Signals ===
        # Bullish crossover: MACD crosses above signal
        bullish_cross = (
            (macd > signal) &
            (macd.shift(1) <= signal.shift(1))
        )

        # Bearish crossover: MACD crosses below signal
        bearish_cross = (
            (macd < signal) &
            (macd.shift(1) >= signal.shift(1))
        )

        # === Zero Line Crossover ===
        # MACD crosses above zero
        zero_cross_up = (macd > 0) & (macd.shift(1) <= 0)

        # MACD crosses below zero
        zero_cross_down = (macd < 0) & (macd.shift(1) >= 0)

        # === Histogram Analysis ===
        if self.use_histogram and histogram is not None:
            # Histogram turns positive (strengthening)
            hist_turning_up = (
                (histogram > 0) &
                (histogram.shift(1) <= 0)
            )

            # Histogram turns negative (weakening)
            hist_turning_down = (
                (histogram < 0) &
                (histogram.shift(1) >= 0)
            )

            # Strong buy: Crossover + histogram confirms
            signals[bullish_cross & hist_turning_up] = SignalType.STRONG_BUY.value
            signals[bearish_cross & hist_turning_down] = SignalType.STRONG_SELL.value

        # Regular crossover signals
        signals[bullish_cross] = SignalType.BUY.value
        signals[bearish_cross] = SignalType.SELL.value

        # Zero line crossover as secondary signals
        signals[zero_cross_up] = SignalType.BUY.value
        signals[zero_cross_down] = SignalType.SELL.value

        # === Momentum Confirmation ===
        if hist_momentum is not None:
            # Confirm buy with positive histogram momentum
            buy_confirmed = hist_momentum > 0
            sell_confirmed = hist_momentum < 0

            signals[(signals == SignalType.BUY.value) & buy_confirmed] = SignalType.BUY.value
            signals[(signals == SignalType.SELL.value) & sell_confirmed] = SignalType.SELL.value

        # === Divergence Signals ===
        if self.use_divergence:
            bullish_div = self.get_indicator('bullish_divergence')
            bearish_div = self.get_indicator('bearish_divergence')

            if bullish_div is not None:
                # Strong buy on bullish divergence
                signals[bullish_div & (macd > signal)] = SignalType.STRONG_BUY.value

            if bearish_div is not None:
                # Strong sell on bearish divergence
                signals[bearish_div & (macd < signal)] = SignalType.STRONG_SELL.value

        # === Histogram Extremes ===
        if histogram is not None:
            # Very strong histogram values
            signals[histogram > histogram.quantile(0.95)] = SignalType.STRONG_BUY.value
            signals[histogram < histogram.quantile(0.05)] = SignalType.STRONG_SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals

    def get_parameters_grid(self) -> dict:
        """Get parameter grid for optimization"""
        return {
            'fast_period': [8, 12, 16],
            'slow_period': [20, 26, 32],
            'signal_period': [7, 9, 11],
            'use_histogram': [True, False],
            'use_divergence': [True, False]
        }


class MACD_HistogramStrategy(BaseStrategy):
    """
    MACD Histogram Strategy - Pure histogram-based signals.

    Focuses on histogram color changes and momentum shifts.
    """

    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        threshold: float = 0.0
    ):
        config = StrategyConfig(
            name=f"MACD_Hist_{fast_period}_{slow_period}",
            description="MACD Histogram Strategy",
            parameters={
                'fast_period': fast_period,
                'slow_period': slow_period,
                'signal_period': signal_period,
                'threshold': threshold
            }
        )

        super().__init__(config)

        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.threshold = threshold

    def calculate_indicators(self) -> None:
        """Calculate MACD histogram"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        ema_fast = close.ewm(span=self.fast_period, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_period, adjust=False).mean()
        macd = ema_fast - ema_slow

        signal = macd.ewm(span=self.signal_period, adjust=False).mean()
        histogram = macd - signal

        self.add_indicator('macd', macd)
        self.add_indicator('signal', signal)
        self.add_indicator('histogram', histogram)

        # Histogram bars
        self.add_indicator('histogram_pos', histogram > self.threshold)
        self.add_indicator('histogram_neg', histogram < self.threshold)

        # Histogram change
        self.add_indicator('hist_change', histogram.diff())

    def generate_signals(self) -> pd.Series:
        """Generate histogram signals"""
        if self.data is None:
            return pd.Series()

        histogram = self.get_indicator('histogram')
        hist_change = self.get_indicator('hist_change')

        if histogram is None:
            return pd.Series(0, index=self.data.index)

        signals = pd.Series(0, index=self.data.index)

        # Histogram turns positive
        turn_positive = (
            (histogram > 0) &
            (histogram.shift(1) <= 0)
        )

        # Histogram turns negative
        turn_negative = (
            (histogram < 0) &
            (histogram.shift(1) >= 0)
        )

        # Histogram strengthening (positive momentum)
        hist_rising = hist_change > 0
        hist_falling = hist_change < 0

        # Strong signals with momentum confirmation
        signals[turn_positive & hist_rising] = SignalType.STRONG_BUY.value
        signals[turn_negative & hist_falling] = SignalType.STRONG_SELL.value

        # Regular signals
        signals[turn_positive] = SignalType.BUY.value
        signals[turn_negative] = SignalType.SELL.value

        # Trend following: stay long while histogram stays positive
        # (only exit on histogram turning negative)
        for i in range(10, len(signals)):
            if histogram.iloc[i] > 0 and histogram.iloc[i-1] > 0:
                if signals.iloc[i] == 0:
                    pass  # Keep existing position signal
            elif histogram.iloc[i] < 0 and histogram.iloc[i-1] < 0:
                if signals.iloc[i] == 0:
                    pass

        self.total_signals = len(signals[signals != 0])

        return signals


class MACD_RSIStrategy(BaseStrategy):
    """
    MACD with RSI Confirmation Strategy.

    Uses MACD for timing and RSI for confirmation.
    """

    def __init__(
        self,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        rsi_period: int = 14,
        rsi_threshold: float = 50.0
    ):
        config = StrategyConfig(
            name=f"MACD_RSI_{macd_fast}_{macd_slow}_{rsi_period}",
            description="MACD with RSI Confirmation",
            parameters={
                'macd_fast': macd_fast,
                'macd_slow': macd_slow,
                'macd_signal': macd_signal,
                'rsi_period': rsi_period,
                'rsi_threshold': rsi_threshold
            }
        )

        super().__init__(config)

        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.rsi_period = rsi_period
        self.rsi_threshold = rsi_threshold

    def calculate_indicators(self) -> None:
        """Calculate MACD and RSI"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        # MACD
        ema_fast = close.ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.macd_slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=self.macd_signal, adjust=False).mean()

        self.add_indicator('macd', macd)
        self.add_indicator('signal', signal)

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
        """Generate MACD+RSI signals"""
        if self.data is None:
            return pd.Series()

        macd = self.get_indicator('macd')
        signal = self.get_indicator('signal')
        rsi = self.get_indicator('rsi')

        if macd is None or signal is None or rsi is None:
            return pd.Series(0, index=self.data.index)

        signals = pd.Series(0, index=self.data.index)

        # MACD crossover
        bullish_cross = (macd > signal) & (macd.shift(1) <= signal.shift(1))
        bearish_cross = (macd < signal) & (macd.shift(1) >= signal.shift(1))

        # RSI confirmation
        rsi_bullish = rsi > self.rsi_threshold
        rsi_bearish = rsi < self.rsi_threshold

        # Confirmed signals
        signals[bullish_cross & rsi_bullish] = SignalType.STRONG_BUY.value
        signals[bearish_cross & rsi_bearish] = SignalType.STRONG_SELL.value

        # Unconfirmed (weaker) signals
        signals[bullish_cross & ~rsi_bullish] = SignalType.BUY.value
        signals[bearish_cross & ~rsi_bearish] = SignalType.SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals
