"""
Feature Engineering - Technical Indicators and Feature Generation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from loguru import logger

from core.logger import data_logger


class TechnicalIndicators:
    """
    Comprehensive technical indicator calculator.
    Implements common and advanced technical analysis indicators.
    """

    def __init__(self, df: pd.DataFrame):
        """
        Initialize with price data.

        Args:
            df: DataFrame with OHLCV data (indexed by timestamp)
        """
        self.df = df.copy()
        self._verify_columns()

    def _verify_columns(self):
        """Verify required columns exist"""
        required = ['open', 'high', 'low', 'close', 'volume']
        missing = [col for col in required if col not in self.df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    # =========================================================================
    # TREND INDICATORS
    # =========================================================================

    def sma(self, column: str = 'close', period: int = 20) -> pd.Series:
        """Simple Moving Average"""
        return self.df[column].rolling(window=period).mean()

    def ema(self, column: str = 'close', period: int = 20) -> pd.Series:
        """Exponential Moving Average"""
        return self.df[column].ewm(span=period, adjust=False).mean()

    def wma(self, column: str = 'close', period: int = 20) -> pd.Series:
        """Weighted Moving Average"""
        weights = np.arange(1, period + 1)
        return self.df[column].rolling(window=period).apply(
            lambda x: np.dot(x, weights) / weights.sum(), raw=True
        )

    def dema(self, column: str = 'close', period: int = 20) -> pd.Series:
        """Double Exponential Moving Average"""
        ema1 = self.ema(column, period)
        ema2 = self.ema(ema1, period)
        return 2 * ema1 - ema2

    def tema(self, column: str = 'close', period: int = 20) -> pd.Series:
        """Triple Exponential Moving Average"""
        ema1 = self.ema(column, period)
        ema2 = self.ema(ema1, period)
        ema3 = self.ema(ema2, period)
        return 3 * ema1 - 3 * ema2 + ema3

    def trima(self, column: str = 'close', period: int = 20) -> pd.Series:
        """Triangular Moving Average"""
        sma1 = self.sma(column, period)
        return self.sma(sma1, period)

    def kama(self, column: str = 'close', period: int = 20) -> pd.Series:
        """Kaufman's Adaptive Moving Average"""
        # Efficiency Ratio (ER)
        change = abs(self.df[column] - self.df[column].shift(period))
        volatility = self.df[column].diff().abs().rolling(window=period).sum()

        er = change / volatility

        # Smoothing constant
        fast = 2 / (2 + 1)
        slow = 2 / (30 + 1)
        sc = (er * (fast - slow) + slow) ** 2

        # KAMA calculation
        kama = pd.Series(index=self.df.index, dtype=float)
        kama.iloc[period] = self.df[column].iloc[period]

        for i in range(period + 1, len(self.df)):
            kama.iloc[i] = kama.iloc[i - 1] + sc.iloc[i] * (
                self.df[column].iloc[i] - kama.iloc[i - 1]
            )

        return kama

    # =========================================================================
    # MOMENTUM INDICATORS
    # =========================================================================

    def rsi(self, column: str = 'close', period: int = 14) -> pd.Series:
        """Relative Strength Index"""
        delta = self.df[column].diff()

        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()

        # Use Wilder's smoothing for subsequent values
        for i in range(period, len(self.df)):
            avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
            avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def macd(
        self,
        column: str = 'close',
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        MACD (Moving Average Convergence Divergence)

        Returns:
            Tuple of (macd_line, signal_line, histogram)
        """
        ema_fast = self.ema(column, fast)
        ema_slow = self.ema(column, slow)

        macd_line = ema_fast - ema_slow
        signal_line = self.ema(macd_line, signal) if isinstance(signal, str) else macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    def stochastic(
        self,
        k_period: int = 14,
        d_period: int = 3,
        smooth_k: int = 3
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Stochastic Oscillator

        Returns:
            Tuple of (%K, %D)
        """
        low_min = self.df['low'].rolling(window=k_period).min()
        high_max = self.df['high'].rolling(window=k_period).max()

        k_raw = 100 * (self.df['close'] - low_min) / (high_max - low_min)

        # Smooth %K
        if smooth_k > 1:
            k = k_raw.rolling(window=smooth_k).mean()
        else:
            k = k_raw

        d = k.rolling(window=d_period).mean()

        return k, d

    def cci(self, period: int = 20) -> pd.Series:
        """Commodity Channel Index"""
        tp = (self.df['high'] + self.df['low'] + self.df['close']) / 3
        sma_tp = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(
            lambda x: np.abs(x - x.mean()).mean()
        )

        cci = (tp - sma_tp) / (0.015 * mad)
        return cci

    def roc(self, column: str = 'close', period: int = 12) -> pd.Series:
        """Rate of Change"""
        return ((self.df[column] - self.df[column].shift(period)) /
                self.df[column].shift(period)) * 100

    def momentum(self, column: str = 'close', period: int = 12) -> pd.Series:
        """Momentum"""
        return self.df[column] - self.df[column].shift(period)

    def williams_r(self, period: int = 14) -> pd.Series:
        """Williams %R"""
        highest_high = self.df['high'].rolling(window=period).max()
        lowest_low = self.df['low'].rolling(window=period).min()

        wr = -100 * (highest_high - self.df['close']) / (highest_high - lowest_low)
        return wr

    # =========================================================================
    # VOLATILITY INDICATORS
    # =========================================================================

    def bollinger_bands(
        self,
        column: str = 'close',
        period: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands

        Returns:
            Tuple of (upper_band, middle_band, lower_band)
        """
        middle = self.sma(column, period)
        std = self.df[column].rolling(window=period).std()

        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)

        return upper, middle, lower

    def atr(self, period: int = 14) -> pd.Series:
        """Average True Range"""
        high = self.df['high']
        low = self.df['low']
        close = self.df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()

        return atr

    def keltner_channels(
        self,
        ema_period: int = 20,
        atr_period: int = 10,
        multiplier: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Keltner Channels

        Returns:
            Tuple of (upper, middle, lower)
        """
        middle = self.ema('close', ema_period)
        atr = self.atr(atr_period)

        upper = middle + (multiplier * atr)
        lower = middle - (multiplier * atr)

        return upper, middle, lower

    def donchian_channels(
        self,
        period: int = 20
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Donchian Channels

        Returns:
            Tuple of (upper, middle, lower)
        """
        upper = self.df['high'].rolling(window=period).max()
        lower = self.df['low'].rolling(window=period).min()
        middle = (upper + lower) / 2

        return upper, middle, lower

    # =========================================================================
    # VOLUME INDICATORS
    # =========================================================================

    def obv(self) -> pd.Series:
        """On-Balance Volume"""
        obv = pd.Series(index=self.df.index, dtype=float)
        obv.iloc[0] = self.df['volume'].iloc[0]

        for i in range(1, len(self.df)):
            if self.df['close'].iloc[i] > self.df['close'].iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] + self.df['volume'].iloc[i]
            elif self.df['close'].iloc[i] < self.df['close'].iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] - self.df['volume'].iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i - 1]

        return obv

    def vwap(self) -> pd.Series:
        """Volume Weighted Average Price"""
        tp = (self.df['high'] + self.df['low'] + self.df['close']) / 3
        cumulative_tp_volume = (tp * self.df['volume']).cumsum()
        cumulative_volume = self.df['volume'].cumsum()

        vwap = cumulative_tp_volume / cumulative_volume
        return vwap

    def mfi(self, period: int = 14) -> pd.Series:
        """Money Flow Index"""
        tp = (self.df['high'] + self.df['low'] + self.df['close']) / 3
        raw_money_flow = tp * self.df['volume']

        # Positive and negative money flow
        positive_flow = raw_money_flow.where(tp > tp.shift(), 0)
        negative_flow = raw_money_flow.where(tp < tp.shift(), 0)

        # Rolling sums
        positive_mf = positive_flow.rolling(window=period).sum()
        negative_mf = negative_flow.rolling(window=period).sum()

        # Money flow ratio
        mf_ratio = positive_mf / negative_mf
        mfi = 100 - (100 / (1 + mf_ratio))

        return mfi

    def cmf(self, period: int = 20) -> pd.Series:
        """Chaikin Money Flow"""
        mf_multiplier = ((self.df['close'] - self.df['low']) -
                        (self.df['high'] - self.df['close'])) / (
                        self.df['high'] - self.df['low']
        )
        mf_volume = mf_multiplier * self.df['volume']

        cmf = mf_volume.rolling(window=period).sum() / \
              self.df['volume'].rolling(window=period).sum()

        return cmf

    def vwma(self, period: int = 20) -> pd.Series:
        """Volume Weighted Moving Average"""
        return (self.df['close'] * self.df['volume']).rolling(
            window=period
        ).sum() / self.df['volume'].rolling(window=period).sum()

    def ad_line(self) -> pd.Series:
        """Accumulation/Distribution Line"""
        mf_multiplier = ((self.df['close'] - self.df['low']) -
                        (self.df['high'] - self.df['close'])) / (
                        self.df['high'] - self.df['low']
        )
        mf_volume = mf_multiplier * self.df['volume']

        return mf_volume.cumsum()

    # =========================================================================
    # ADVANCED INDICATORS
    # =========================================================================

    def ichimoku(
        self
    ) -> Dict[str, pd.Series]:
        """
        Ichimoku Cloud

        Returns:
            Dict with all Ichimoku components
        """
        nine_period_high = self.df['high'].rolling(window=9).max()
        nine_period_low = self.df['low'].rolling(window=9).min()
        tenkan_sen = (nine_period_high + nine_period_low) / 2

        twenty_six_period_high = self.df['high'].rolling(window=26).max()
        twenty_six_period_low = self.df['low'].rolling(window=26).min()
        kijun_sen = (twenty_six_period_high + twenty_six_period_low) / 2

        senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(26)

        fifty_two_period_high = self.df['high'].rolling(window=52).max()
        fifty_two_period_low = self.df['low'].rolling(window=52).min()
        senkou_span_b = ((fifty_two_period_high + fifty_two_period_low) / 2).shift(26)

        chikou_span = self.df['close'].shift(-26)

        return {
            'tenkan_sen': tenkan_sen,
            'kijun_sen': kijun_sen,
            'senkou_span_a': senkou_span_a,
            'senkou_span_b': senkou_span_b,
            'chikou_span': chikou_span
        }

    def parabolic_sar(
        self,
        acceleration: float = 0.02,
        maximum: float = 0.2
    ) -> pd.Series:
        """Parabolic SAR"""
        sar = pd.Series(index=self.df.index, dtype=float)
        trend = pd.Series(1, index=self.df.index)  # 1 for uptrend, -1 for downtrend

        sar.iloc[0] = self.df['low'].iloc[0]
        af = acceleration
        ep = self.df['high'].iloc[0]

        for i in range(1, len(self.df)):
            prior_sar = sar.iloc[i - 1]
            prior_trend = trend.iloc[i - 1]

            if prior_trend == 1:
                # Uptrend
                sar.iloc[i] = prior_sar + af * (ep - prior_sar)

                if self.df['low'].iloc[i] < sar.iloc[i]:
                    trend.iloc[i] = -1
                    sar.iloc[i] = ep
                    ep = self.df['low'].iloc[i]
                    af = acceleration
                else:
                    trend.iloc[i] = 1
                    if self.df['high'].iloc[i] > ep:
                        ep = self.df['high'].iloc[i]
                        af = min(af + acceleration, maximum)
            else:
                # Downtrend
                sar.iloc[i] = prior_sar - af * (prior_sar - ep)

                if self.df['high'].iloc[i] > sar.iloc[i]:
                    trend.iloc[i] = 1
                    sar.iloc[i] = ep
                    ep = self.df['high'].iloc[i]
                    af = acceleration
                else:
                    trend.iloc[i] = -1
                    if self.df['low'].iloc[i] < ep:
                        ep = self.df['low'].iloc[i]
                        af = min(af + acceleration, maximum)

        return sar

    def adx(self, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Average Directional Index

        Returns:
            Tuple of (ADX, +DI, -DI)
        """
        high = self.df['high']
        low = self.df['low']
        close = self.df['close']

        # True Range
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Directional Movement
        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm[plus_dm < 0] = 0
        plus_dm[plus_dm < minus_dm] = 0
        minus_dm[minus_dm < 0] = 0
        minus_dm[minus_dm < plus_dm] = 0

        # Smoothed values
        atr = tr.rolling(window=period).mean()
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)

        # ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()

        return adx, plus_di, minus_di

    # =========================================================================
    # PATTERN DETECTION
    # =========================================================================

    def detect_candlestick_patterns(self) -> Dict[str, pd.Series]:
        """
        Detect common candlestick patterns.

        Returns:
            Dict of pattern name to boolean series
        """
        patterns = {}

        # Doji
        patterns['doji'] = abs(
            self.df['close'] - self.df['open']
        ) < (0.1 * (self.df['high'] - self.df['low']))

        # Hammer (bullish reversal)
        body = abs(self.df['close'] - self.df['open'])
        lower_shadow = self.df[['open', 'close']].min(axis=1) - self.df['low']
        upper_shadow = self.df['high'] - self.df[['open', 'close']].max(axis=1)

        patterns['hammer'] = (
            (lower_shadow > 2 * body) &
            (upper_shadow < 0.3 * body) &
            (self.df['close'] > self.df['open'])
        )

        # Shooting Star (bearish reversal)
        patterns['shooting_star'] = (
            (upper_shadow > 2 * body) &
            (lower_shadow < 0.3 * body) &
            (self.df['close'] < self.df['open'])
        )

        # Engulfing Bullish
        patterns['engulfing_bullish'] = (
            (self.df['close'].shift(1) < self.df['open'].shift(1)) &
            (self.df['close'] > self.df['open']) &
            (self.df['close'] > self.df['open'].shift(1)) &
            (self.df['open'] < self.df['close'].shift(1))
        )

        # Engulfing Bearish
        patterns['engulfing_bearish'] = (
            (self.df['close'].shift(1) > self.df['open'].shift(1)) &
            (self.df['close'] < self.df['open']) &
            (self.df['close'] < self.df['open'].shift(1)) &
            (self.df['open'] > self.df['close'].shift(1))
        )

        return patterns


class FeatureGenerator:
    """
    Generate comprehensive feature sets for machine learning models.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.ti = TechnicalIndicators(df)

    def generate_all_features(
        self,
        include_patterns: bool = True
    ) -> pd.DataFrame:
        """
        Generate comprehensive feature set.

        Args:
            include_patterns: Include candlestick pattern features

        Returns:
            DataFrame with all generated features
        """
        features = pd.DataFrame(index=self.df.index)

        # Price features
        features['returns'] = self.df['close'].pct_change()
        features['log_returns'] = np.log(self.df['close'] / self.df['close'].shift(1))
        features['high_low_ratio'] = self.df['high'] / self.df['low']
        features['close_open_ratio'] = self.df['close'] / self.df['open']
        features['volume_change'] = self.df['volume'].pct_change()

        # Moving averages
        for period in [5, 10, 20, 50, 100, 200]:
            features[f'sma_{period}'] = self.ti.sma('close', period)
            features[f'ema_{period}'] = self.ti.ema('close', period)
            features[f'sma_{period}_ratio'] = self.df['close'] / features[f'sma_{period}']
            features[f'ema_{period}_ratio'] = self.df['close'] / features[f'ema_{period}']

        # RSI
        features['rsi_14'] = self.ti.rsi('close', 14)
        features['rsi_7'] = self.ti.rsi('close', 7)
        features['rsi_28'] = self.ti.rsi('close', 28)

        # MACD
        macd, signal, hist = self.ti.macd()
        features['macd'] = macd
        features['macd_signal'] = signal
        features['macd_hist'] = hist
        features['macd_crossover'] = (macd > signal).astype(int)

        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self.ti.bollinger_bands()
        features['bb_upper'] = bb_upper
        features['bb_middle'] = bb_middle
        features['bb_lower'] = bb_lower
        features['bb_width'] = (bb_upper - bb_lower) / bb_middle
        features['bb_position'] = (self.df['close'] - bb_lower) / (bb_upper - bb_lower)

        # ATR
        features['atr_14'] = self.ti.atr(14)
        features['atr_7'] = self.ti.atr(7)

        # Stochastic
        k, d = self.ti.stochastic()
        features['stoch_k'] = k
        features['stoch_d'] = d

        # CCI
        features['cci_20'] = self.ti.cci(20)

        # ADX
        adx, plus_di, minus_di = self.ti.adx()
        features['adx'] = adx
        features['plus_di'] = plus_di
        features['minus_di'] = minus_di

        # Williams %R
        features['williams_r'] = self.ti.williams_r(14)

        # ROC
        features['roc_12'] = self.ti.roc('close', 12)
        features['roc_26'] = self.ti.roc('close', 26)

        # Momentum
        features['momentum_12'] = self.ti.momentum('close', 12)

        # Volume indicators
        features['obv'] = self.ti.obv()
        features['vwap'] = self.ti.vwap()
        features['mfi_14'] = self.ti.mfi(14)
        features['cmf_20'] = self.ti.cmf(20)
        features['vwma_20'] = self.ti.vwma(20)

        # Volume MA
        features['volume_sma_20'] = self.ti.sma('volume', 20)
        features['volume_ratio'] = self.df['volume'] / features['volume_sma_20']

        # Keltner Channels
        kc_upper, kc_middle, kc_lower = self.ti.keltner_channels()
        features['kc_upper'] = kc_upper
        features['kc_middle'] = kc_middle
        features['kc_lower'] = kc_lower

        # Ichimoku
        ichimoku = self.ti.ichimoku()
        for key, value in ichimoku.items():
            features[f'ichimoku_{key}'] = value

        # Lagged features
        for lag in [1, 2, 3, 5, 10]:
            features[f'returns_lag_{lag}'] = features['returns'].shift(lag)
            features[f'volume_ratio_lag_{lag}'] = features['volume_ratio'].shift(lag)

        # Rolling statistics
        for window in [5, 10, 20]:
            features[f'close_rolling_std_{window}'] = self.df['close'].rolling(window).std()
            features[f'volume_rolling_mean_{window}'] = self.df['volume'].rolling(window).mean()
            features[f'returns_rolling_mean_{window}'] = features['returns'].rolling(window).mean()
            features[f'returns_rolling_std_{window}'] = features['returns'].rolling(window).std()

        # Candlestick patterns
        if include_patterns:
            patterns = self.ti.detect_candlestick_patterns()
            for pattern, values in patterns.items():
                features[f'pattern_{pattern}'] = values.astype(int)

        # Fill NaN values
        features = features.fillna(0).replace([np.inf, -np.inf], 0)

        return features

    def generate_target(
        self,
        horizon: int = 1,
        mode: str = 'classification'
    ) -> Union[pd.Series, pd.DataFrame]:
        """
        Generate target variable for ML.

        Args:
            horizon: Prediction horizon in periods
            mode: 'classification' (up/down) or 'regression' (price change)

        Returns:
            Target series or DataFrame
        """
        future_return = self.df['close'].shift(-horizon) / self.df['close'] - 1

        if mode == 'classification':
            # Binary classification: 1 if price goes up, 0 if down
            return (future_return > 0).astype(int)
        else:
            # Regression: actual return value
            return future_return


def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience function to calculate all technical indicators.

    Args:
        df: OHLCV DataFrame

    Returns:
        DataFrame with all indicators added
    """
    result = df.copy()
    ti = TechnicalIndicators(result)

    # Add key indicators as columns
    result['sma_20'] = ti.sma('close', 20)
    result['sma_50'] = ti.sma('close', 50)
    result['ema_12'] = ti.ema('close', 12)
    result['ema_26'] = ti.ema('close', 26)
    result['rsi_14'] = ti.rsi('close', 14)

    macd, signal, hist = ti.macd()
    result['macd'] = macd
    result['macd_signal'] = signal
    result['macd_hist'] = hist

    bb_upper, bb_middle, bb_lower = ti.bollinger_bands()
    result['bb_upper'] = bb_upper
    result['bb_middle'] = bb_middle
    result['bb_lower'] = bb_lower

    result['atr_14'] = ti.atr(14)

    k, d = ti.stochastic()
    result['stoch_k'] = k
    result['stoch_d'] = d

    result['obv'] = ti.obv()
    result['vwap'] = ti.vwap()

    return result
