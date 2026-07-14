"""
Sample Data Generator - Generate Synthetic Market Data
For testing and demonstration without API access
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Tuple
from loguru import logger


class MarketDataGenerator:
    """
    Generate realistic synthetic market data for testing trading strategies.
    Includes various market regimes (trending, ranging, volatile).
    """

    def __init__(
        self,
        initial_price: float = 30000,
        volatility: float = 0.02,
        seed: Optional[int] = None
    ):
        """
        Initialize generator.

        Args:
            initial_price: Starting price
            volatility: Daily volatility (standard deviation of returns)
            seed: Random seed for reproducibility
        """
        self.initial_price = initial_price
        self.volatility = volatility
        self.rng = np.random.default_rng(seed)

    def generate_ohlcv(
        self,
        n_days: int = 365,
        timeframe: str = '1D',
        trend: str = 'random',
        include_patterns: bool = True
    ) -> pd.DataFrame:
        """
        Generate synthetic OHLCV data.

        Args:
            n_days: Number of days
            timeframe: Timeframe (1m, 5m, 1h, 1d)
            trend: Market regime ('trending', 'ranging', 'volatile', 'random')
            include_patterns: Include candlestick patterns

        Returns:
            DataFrame with OHLCV data
        """
        logger.info(f"Generating {n_days} days of {timeframe} data...")

        # Convert timeframe to periods per day
        tf_map = {
            '1m': 1440, '5m': 288, '15m': 96,
            '30m': 48, '1h': 24, '4h': 6,
            '1d': 1
        }
        periods_per_day = tf_map.get(timeframe, 1)
        n_periods = n_days * periods_per_day

        # Generate timestamps
        if periods_per_day == 1:
            dates = pd.date_range(end=datetime.now(), periods=n_days, freq='D')
        else:
            dates = pd.date_range(end=datetime.now(), periods=n_periods, freq=timeframe)

        # Generate returns based on trend
        returns = self._generate_returns(n_periods, trend)

        # Generate prices using geometric Brownian motion
        prices = self.initial_price * np.exp(np.cumsum(returns))

        # Generate OHLC
        ohlc = self._generate_ohlc_from_prices(prices)

        # Create DataFrame
        df = pd.DataFrame({
            'open': ohlc['open'],
            'high': ohlc['high'],
            'low': ohlc['low'],
            'close': ohlc['close'],
            'volume': self._generate_volume(n_periods)
        }, index=dates)

        logger.info(f"Generated {len(df)} candles")

        return df

    def _generate_returns(self, n_periods: int, trend: str) -> np.ndarray:
        """Generate returns based on market regime"""
        dt = 1 / (252 * 24)  # Intraday time step

        if trend == 'trending':
            # Strong upward trend
            drift = 0.0005  # Daily drift
            shock = self.rng.normal(0, self.volatility * np.sqrt(dt), n_periods)
            returns = drift + shock

        elif trend == 'bearish':
            # Downward trend
            drift = -0.0003
            shock = self.rng.normal(0, self.volatility * np.sqrt(dt), n_periods)
            returns = drift + shock

        elif trend == 'volatile':
            # High volatility
            drift = 0
            shock = self.rng.normal(0, self.volatility * 1.5 * np.sqrt(dt), n_periods)
            returns = shock

        elif trend == 'ranging':
            # Mean-reverting (ranging)
            drift = 0
            returns = self.rng.normal(0, self.volatility * 0.7 * np.sqrt(dt), n_periods)

        else:  # 'random'
            # Random walk
            drift = 0
            returns = self.rng.normal(0, self.volatility * np.sqrt(dt), n_periods)

        return returns

    def _generate_ohlc_from_prices(
        self,
        close_prices: np.ndarray
    ) -> dict:
        """Generate OHLC from close prices"""
        n = len(close_prices)

        # Calculate open-high-low-close
        open_prices = np.roll(close_prices, 1)
        open_prices[0] = close_prices[0] * 0.99

        # High and low with some randomness
        high_offset = np.abs(self.rng.normal(0, 0.005, n)) * close_prices
        low_offset = np.abs(self.rng.normal(0, 0.005, n)) * close_prices

        high_prices = np.maximum.reduce([close_prices, open_prices]) + high_offset
        low_prices = np.minimum.reduce([close_prices, open_prices]) - low_offset

        # Ensure OHLC relationships are valid
        for i in range(n):
            high_prices[i] = max(high_prices[i], close_prices[i], open_prices[i])
            low_prices[i] = min(low_prices[i], close_prices[i], open_prices[i])

        return {
            'open': open_prices,
            'high': high_prices,
            'low': low_prices,
            'close': close_prices
        }

    def _generate_volume(self, n_periods: int) -> np.ndarray:
        """Generate realistic volume data"""
        # Base volume with random variation
        base_volume = 1000000  # 1M base
        volume = self.rng.lognormal(
            mean=np.log(base_volume),
            sigma=0.5,
            size=n_periods
        )

        return volume.astype(int)

    def add_candlestick_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add candlestick pattern labels"""
        # Doji
        body = abs(df['close'] - df['open'])
        wick = df['high'] - df['low']
        df['pattern_doji'] = body < (0.1 * wick)

        # Hammer
        lower_wick = df[['open', 'close']].min(axis=1) - df['low']
        upper_wick = df['high'] - df[['open', 'close']].max(axis=1)
        df['pattern_hammer'] = (
            (lower_wick > 2 * body) &
            (upper_wick < 0.3 * body) &
            (df['close'] > df['open'])
        )

        # Engulfing
        df['pattern_engulfing_bullish'] = (
            (df['close'].shift(1) < df['open'].shift(1)) &
            (df['close'] > df['open']) &
            (df['close'] > df['open'].shift(1)) &
            (df['open'] < df['close'].shift(1))
        )

        return df


def generate_test_dataset(
    symbol: str = 'BTCUSDT',
    timeframes: list = None,
    n_days: int = 365
) -> dict:
    """
    Generate complete test dataset for multiple timeframes.

    Args:
        symbol: Symbol name
        timeframes: List of timeframes
        n_days: Days per timeframe

    Returns:
        Dict mapping timeframe to DataFrame
    """
    if timeframes is None:
        timeframes = ['1m', '5m', '1h', '4h', '1d']

    logger.info(f"Generating test dataset for {symbol}")

    generator = MarketDataGenerator(initial_price=30000, volatility=0.025, seed=42)

    datasets = {}
    for tf in timeframes:
        logger.info(f"Generating {tf} data...")

        # Different characteristics per timeframe
        if tf == '1d':
            df = generator.generate_ohlcv(n_days=n_days, timeframe=tf, trend='trending')
        elif tf in ['4h', '1h']:
            df = generator.generate_ohlcv(n_days=n_days, timeframe=tf, trend='random')
        else:
            df = generator.generate_ohlcv(n_days=min(n_days, 30), timeframe=tf, trend='volatile')

        datasets[tf] = df

    logger.info(f"Generated {len(datasets)} timeframes")

    return datasets


def save_test_data(datasets: dict, output_dir: str = 'data/test') -> None:
    """Save test datasets to CSV"""
    from pathlib import Path
    import os

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for tf, df in datasets.items():
        filepath = output_path / f"sample_{tf}.csv"
        df.to_csv(filepath)
        logger.info(f"Saved {filepath}")


# Example usage
if __name__ == '__main__':
    # Generate sample data
    generator = MarketDataGenerator(initial_price=30000, seed=42)
    df = generator.generate_ohlcv(n_days=365, timeframe='1d', trend='trending')

    # Save
    df.to_csv('data/sample_1d.csv')
    print(f"Generated {len(df)} candles")
    print(df.head())
    print(f"\nPrice range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")
