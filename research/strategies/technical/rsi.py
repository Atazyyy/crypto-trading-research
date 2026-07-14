"""
RSI (Relative Strength Index) Strategy
Mean reversion and momentum oscillator strategy
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple

from research.strategies.base import BaseStrategy, StrategyConfig, SignalType


class RSIStrategy(BaseStrategy):
    """
    RSI Strategy - Classic oscillator-based trading.

    Uses RSI overbought/oversold levels to identify potential reversals:
    - BUY when RSI crosses below oversold and then moves above
    - SELL when RSI crosses above overbought and then moves below
    """

    def __init__(
        self,
        period: int = 14,
        overbought: float = 70.0,
        oversold: float = 30.0,
        use_divergence: bool = True,
        use_failure_swings: bool = False,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.04
    ):
        """
        Initialize RSI Strategy.

        Args:
            period: RSI lookback period
            overbought: Overbought threshold
            oversold: Oversold threshold
            use_divergence: Use RSI divergence for signals
            use_failure_swings: Use failure swing patterns
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
        """
        config = StrategyConfig(
            name=f"RSI_{period}_{oversold}_{overbought}",
            description=f"RSI Strategy ({period}-period, {oversold}/{overbought})",
            parameters={
                'period': period,
                'overbought': overbought,
                'oversold': oversold,
                'use_divergence': use_divergence,
                'use_failure_swings': use_failure_swings
            },
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct
        )

        super().__init__(config)

        self.period = period
        self.overbought = overbought
        self.oversold = oversold
        self.use_divergence = use_divergence
        self.use_failure_swings = use_failure_swings

    def calculate_indicators(self) -> None:
        """Calculate RSI and related indicators"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        # Calculate RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # Wilder's smoothing
        avg_gain = gain.rolling(window=self.period).mean()
        avg_loss = loss.rolling(window=self.period).mean()

        for i in range(self.period, len(df)):
            avg_gain.iloc[i] = (
                avg_gain.iloc[i - 1] * (self.period - 1) + gain.iloc[i]
            ) / self.period
            avg_loss.iloc[i] = (
                avg_loss.iloc[i - 1] * (self.period - 1) + loss.iloc[i]
            ) / self.period

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        self.add_indicator('rsi', rsi)

        # RSI smoothed (moving average of RSI)
        self.add_indicator('rsi_ma', rsi.rolling(3).mean())

        # RSI momentum
        self.add_indicator('rsi_momentum', rsi - rsi.shift(self.period))

        # RSI rate of change
        self.add_indicator('rsi_roc', rsi.pct_change(self.period))

        # Divergence calculation
        if self.use_divergence:
            self._calculate_divergence(close, rsi)

    def _calculate_divergence(self, close: pd.Series, rsi: pd.Series) -> None:
        """Calculate price-RSI divergence"""
        # Find swing highs and lows
        swing_highs = (
            (close.shift(1) > close) &
            (close.shift(1) > close.shift(2))
        )
        swing_lows = (
            (close.shift(1) < close) &
            (close.shift(1) < close.shift(2))
        )

        # RSI at swing points
        rsi_at_highs = rsi.where(swing_highs)
        rsi_at_lows = rsi.where(swing_lows)

        # Bullish divergence: Price makes lower low, RSI makes higher low
        bullish_div = (
            (close < close.shift(self.period * 2)) &
            (rsi > rsi.shift(self.period * 2))
        )

        # Bearish divergence: Price makes higher high, RSI makes lower high
        bearish_div = (
            (close > close.shift(self.period * 2)) &
            (rsi < rsi.shift(self.period * 2))
        )

        self.add_indicator('bullish_divergence', bullish_div)
        self.add_indicator('bearish_divergence', bearish_div)

    def generate_signals(self) -> pd.Series:
        """Generate RSI trading signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        rsi = self.get_indicator('rsi')

        if rsi is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # Basic overbought/oversold signals
        # RSI crosses above oversold level (bullish)
        rsi_cross_up = (rsi > self.oversold) & (rsi.shift(1) <= self.oversold)

        # RSI crosses below overbought level (bearish)
        rsi_cross_down = (rsi < self.overbought) & (rsi.shift(1) >= self.overbought)

        # RSI has been oversold and now rising
        rsi_oversold_rising = (
            (rsi > self.oversold) &
            (rsi.shift(1) <= self.oversold) &
            (rsi > rsi.shift(1))
        )

        # RSI has been overbought and now falling
        rsi_overbought_falling = (
            (rsi < self.overbought) &
            (rsi.shift(1) >= self.overbought) &
            (rsi < rsi.shift(1))
        )

        # Strong signals based on extreme readings
        signals[rsi < 20] = SignalType.STRONG_BUY.value  # Very oversold
        signals[rsi > 80] = SignalType.STRONG_SELL.value  # Very overbought

        # Regular signals
        signals[rsi_cross_up] = SignalType.BUY.value
        signals[rsi_cross_down] = SignalType.SELL.value

        # Momentum confirmation
        rsi_momentum = self.get_indicator('rsi_momentum')
        if rsi_momentum is not None:
            # Confirm buy with positive momentum
            signals[(signals == SignalType.BUY.value) & (rsi_momentum > 0)] = SignalType.BUY.value
            # Confirm sell with negative momentum
            signals[(signals == SignalType.SELL.value) & (rsi_momentum < 0)] = SignalType.SELL.value

        # Divergence signals
        if self.use_divergence:
            bullish_div = self.get_indicator('bullish_divergence')
            bearish_div = self.get_indicator('bearish_divergence')

            if bullish_div is not None:
                signals[bullish_div & (rsi < 50)] = SignalType.STRONG_BUY.value

            if bearish_div is not None:
                signals[bearish_div & (rsi > 50)] = SignalType.STRONG_SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals

    def get_parameters_grid(self) -> dict:
        """Get parameter grid for optimization"""
        return {
            'period': [7, 14, 21],
            'overbought': [65, 70, 75, 80],
            'oversold': [20, 25, 30, 35],
            'use_divergence': [True, False]
        }


class RSI_MA_Strategy(BaseStrategy):
    """
    RSI with Moving Average Filter Strategy.

    Combines RSI signals with trend confirmation from MA:
    - Only take RSI BUY signals when price is above MA (uptrend)
    - Only take RSI SELL signals when price is below MA (downtrend)
    """

    def __init__(
        self,
        rsi_period: int = 14,
        ma_period: int = 50,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        ma_type: str = 'ema'
    ):
        config = StrategyConfig(
            name=f"RSI_MA_{ma_type.upper()}_{rsi_period}_{ma_period}",
            description="RSI with MA Filter",
            parameters={
                'rsi_period': rsi_period,
                'ma_period': ma_period,
                'rsi_oversold': rsi_oversold,
                'rsi_overbought': rsi_overbought,
                'ma_type': ma_type
            }
        )

        super().__init__(config)

        self.rsi_period = rsi_period
        self.ma_period = ma_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.ma_type = ma_type

    def calculate_indicators(self) -> None:
        """Calculate RSI and MA indicators"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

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

        # MA
        if self.ma_type == 'ema':
            ma = close.ewm(span=self.ma_period, adjust=False).mean()
        else:
            ma = close.rolling(self.ma_period).mean()

        self.add_indicator('ma', ma)

        # Price relative to MA
        self.add_indicator('price_vs_ma', close / ma - 1)

    def generate_signals(self) -> pd.Series:
        """Generate filtered RSI signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        rsi = self.get_indicator('rsi')
        ma = self.get_indicator('ma')
        price_vs_ma = self.get_indicator('price_vs_ma')

        if rsi is None or ma is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # Trend filter
        uptrend = price_vs_ma > 0
        downtrend = price_vs_ma < 0

        # RSI signals
        rsi_cross_up = (rsi > self.rsi_oversold) & (rsi.shift(1) <= self.rsi_oversold)
        rsi_cross_down = (rsi < self.rsi_overbought) & (rsi.shift(1) >= self.rsi_overbought)

        # Apply trend filter
        signals[rsi_cross_up & uptrend] = SignalType.BUY.value
        signals[rsi_cross_down & downtrend] = SignalType.SELL.value

        # Allow reversal signals in strong trends
        signals[rsi < 15] = SignalType.STRONG_BUY.value
        signals[rsi > 85] = SignalType.STRONG_SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals


class StochasticRSIStrategy(BaseStrategy):
    """
    Stochastic RSI Strategy.

    Combines Stochastic oscillator with RSI for more responsive signals.
    """

    def __init__(
        self,
        rsi_period: int = 14,
        stoch_period: int = 14,
        k_period: int = 3,
        d_period: int = 3,
        overbought: float = 80.0,
        oversold: float = 20.0
    ):
        config = StrategyConfig(
            name=f"StochRSI_{rsi_period}_{stoch_period}_{k_period}",
            description="Stochastic RSI Strategy",
            parameters={
                'rsi_period': rsi_period,
                'stoch_period': stoch_period,
                'k_period': k_period,
                'd_period': d_period,
                'overbought': overbought,
                'oversold': oversold
            }
        )

        super().__init__(config)

        self.rsi_period = rsi_period
        self.stoch_period = stoch_period
        self.k_period = k_period
        self.d_period = d_period
        self.overbought = overbought
        self.oversold = oversold

    def calculate_indicators(self) -> None:
        """Calculate Stochastic RSI"""
        if self.data is None:
            return

        df = self.data
        close = df['close']

        # Calculate RSI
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

        # Calculate Stochastic of RSI
        lowest_rsi = rsi.rolling(self.stoch_period).min()
        highest_rsi = rsi.rolling(self.stoch_period).max()

        stoch_rsi = 100 * (rsi - lowest_rsi) / (highest_rsi - lowest_rsi)
        stoch_rsi = stoch_rsi.fillna(50)

        self.add_indicator('stoch_rsi', stoch_rsi)

        # %K and %D
        self.add_indicator('stoch_k', stoch_rsi.rolling(self.k_period).mean())
        self.add_indicator('stoch_d', self.get_indicator('stoch_k').rolling(self.d_period).mean())

    def generate_signals(self) -> pd.Series:
        """Generate Stochastic RSI signals"""
        if self.data is None:
            return pd.Series()

        df = self.data
        stoch_k = self.get_indicator('stoch_k')
        stoch_d = self.get_indicator('stoch_d')

        if stoch_k is None or stoch_d is None:
            return pd.Series(0, index=df.index)

        signals = pd.Series(0, index=df.index)

        # K crosses above D in oversold territory
        bullish_cross = (
            (stoch_k > stoch_d) &
            (stoch_k.shift(1) <= stoch_d.shift(1)) &
            (stoch_k < self.oversold)
        )

        # K crosses below D in overbought territory
        bearish_cross = (
            (stoch_k < stoch_d) &
            (stoch_k.shift(1) >= stoch_d.shift(1)) &
            (stoch_k > self.overbought)
        )

        # Extreme signals
        signals[stoch_k < 10] = SignalType.STRONG_BUY.value
        signals[stoch_k > 90] = SignalType.STRONG_SELL.value

        signals[bullish_cross] = SignalType.BUY.value
        signals[bearish_cross] = SignalType.SELL.value

        self.total_signals = len(signals[signals != 0])

        return signals
