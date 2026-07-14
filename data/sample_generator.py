"""
Sample Data Generator - Generate Realistic Synthetic Market Data
For testing and demonstration without API access
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, List
from loguru import logger


class MarketDataGenerator:
    """
    Generate realistic synthetic market data for testing trading strategies.
    Includes various market regimes with realistic price patterns.
    """

    def __init__(
        self,
        initial_price: float = 30000,
        volatility: float = 0.02,
        seed: Optional[int] = None
    ):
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
        """Generate synthetic OHLCV data with realistic patterns."""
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
        dates = pd.date_range(end=datetime.now(), periods=n_periods, freq=timeframe)

        # Generate prices with realistic patterns
        prices = self._generate_realistic_prices(n_periods, trend, periods_per_day)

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

    def _generate_realistic_prices(
        self,
        n_periods: int,
        trend: str,
        periods_per_day: int
    ) -> np.ndarray:
        """Generate prices with realistic market behavior"""
        dt = 1 / (252 * periods_per_day)

        if trend == 'trending':
            prices = self._generate_trending_market(n_periods, dt)
        elif trend == 'bearish':
            prices = self._generate_bearish_market(n_periods, dt)
        elif trend == 'volatile':
            prices = self._generate_volatile_market(n_periods, dt)
        elif trend == 'ranging':
            prices = self._generate_ranging_market(n_periods)
        elif trend == 'bull_flag':
            prices = self._generate_bull_flag(n_periods)
        else:
            prices = self._generate_random_walk(n_periods, dt)

        return prices

    def _generate_trending_market(self, n_periods: int, dt: float) -> np.ndarray:
        """Generate trending market with clear trends"""
        prices = np.zeros(n_periods)
        prices[0] = self.initial_price

        # Trend direction
        trend_direction = 1  # Uptrend

        for i in range(1, n_periods):
            # Drift with momentum
            drift = 0.0004 * trend_direction
            shock = self.rng.normal(0, self.volatility * np.sqrt(dt))

            # Add some momentum
            if i > 1:
                momentum = 0.1 * (prices[i-1] - prices[i-2]) / prices[i-2]
            else:
                momentum = 0

            ret = drift + shock + momentum
            prices[i] = prices[i-1] * (1 + ret)

        return prices

    def _generate_bearish_market(self, n_periods: int, dt: float) -> np.ndarray:
        """Generate bearish market"""
        prices = np.zeros(n_periods)
        prices[0] = self.initial_price

        drift = -0.0003

        for i in range(1, n_periods):
            shock = self.rng.normal(0, self.volatility * 1.1 * np.sqrt(dt))
            ret = drift + shock
            prices[i] = prices[i-1] * (1 + ret)

        return prices

    def _generate_volatile_market(self, n_periods: int, dt: float) -> np.ndarray:
        """Generate volatile market with big swings"""
        prices = np.zeros(n_periods)
        prices[0] = self.initial_price

        for i in range(1, n_periods):
            # Higher volatility
            shock = self.rng.normal(0, self.volatility * 2 * np.sqrt(dt))

            # Occasional big moves
            if self.rng.random() < 0.05:
                shock += self.rng.choice([-1, 1]) * self.volatility * 3

            prices[i] = prices[i-1] * (1 + shock)

        return prices

    def _generate_ranging_market(self, n_periods: int) -> np.ndarray:
        """Generate ranging market with clear support/resistance"""
        prices = np.zeros(n_periods)
        prices[0] = self.initial_price

        range_high = self.initial_price * 1.05
        range_low = self.initial_price * 0.95

        for i in range(1, n_periods):
            # Mean reversion
            center = (range_high + range_low) / 2
            mean_reversion = (center - prices[i-1]) * 0.01
            random_move = self.rng.normal(0, self.volatility * 0.3)

            ret = mean_reversion / prices[i-1] + random_move
            prices[i] = prices[i-1] * (1 + ret)

        return prices

    def _generate_bull_flag(self, n_periods: int) -> np.ndarray:
        """Generate bull flag pattern"""
        prices = np.zeros(n_periods)
        prices[0] = self.initial_price

        # Phase 1: Strong uptrend (pole)
        pole_end = n_periods // 4
        for i in range(1, pole_end):
            ret = self.rng.normal(0.0008, self.volatility * np.sqrt(1/252))
            prices[i] = prices[i-1] * (1 + ret)

        pole_height = prices[pole_end - 1] - prices[0]

        # Phase 2: Consolidation (flag)
        flag_end = n_periods // 2
        for i in range(pole_end, flag_end):
            # Price drifts down slightly
            ret = self.rng.normal(-0.0001, self.volatility * 0.5 * np.sqrt(1/252))
            prices[i] = prices[i-1] * (1 + ret)

        # Phase 3: Continuation
        for i in range(flag_end, n_periods):
            ret = self.rng.normal(0.0005, self.volatility * np.sqrt(1/252))
            prices[i] = prices[i-1] * (1 + ret)

        return prices

    def _generate_random_walk(self, n_periods: int, dt: float) -> np.ndarray:
        """Generate random walk"""
        prices = np.zeros(n_periods)
        prices[0] = self.initial_price

        for i in range(1, n_periods):
            ret = self.rng.normal(0, self.volatility * np.sqrt(dt))
            prices[i] = prices[i-1] * (1 + ret)

        return prices

    def _generate_ohlc_from_prices(self, close_prices: np.ndarray) -> dict:
        """Generate OHLC from close prices with realistic wicks"""
        n = len(close_prices)

        # Open prices
        open_prices = np.roll(close_prices, 1)
        open_prices[0] = close_prices[0] * self.rng.uniform(0.99, 1.01)

        # High and low with realistic wicks
        high_prices = np.zeros(n)
        low_prices = np.zeros(n)

        for i in range(n):
            wick_factor = self.rng.uniform(0.002, 0.01)

            high_prices[i] = close_prices[i] * (1 + wick_factor)
            low_prices[i] = close_prices[i] * (1 - wick_factor)

            # Sometimes open is extreme
            if self.rng.random() > 0.6:
                high_prices[i] = max(high_prices[i], open_prices[i])
                low_prices[i] = min(low_prices[i], open_prices[i])

            # Ensure valid OHLC
            high_prices[i] = max(high_prices[i], close_prices[i], open_prices[i])
            low_prices[i] = min(low_prices[i], close_prices[i], open_prices[i])

        return {
            'open': open_prices,
            'high': high_prices,
            'low': low_prices,
            'close': close_prices
        }

    def _generate_volume(self, n_periods: int) -> np.ndarray:
        """Generate realistic volume"""
        base_volume = 1000000
        volume = self.rng.lognormal(
            mean=np.log(base_volume),
            sigma=0.5,
            size=n_periods
        ).astype(int)

        # Volume spikes
        for _ in range(n_periods // 20):
            spike_idx = self.rng.integers(0, n_periods)
            volume[spike_idx] *= self.rng.uniform(3, 8)

        return volume


def generate_test_dataset(symbol: str = 'BTCUSDT', timeframes: List[str] = None) -> dict:
    """Generate complete test dataset"""
    if timeframes is None:
        timeframes = ['1m', '5m', '1h', '4h', '1d']

    logger.info(f"Generating test dataset for {symbol}")

    patterns = {
        '1d': 'bull_flag',
        '4h': 'trending',
        '1h': 'ranging',
        '5m': 'volatile',
        '1m': 'random'
    }

    datasets = {}
    for tf in timeframes:
        logger.info(f"Generating {tf} data...")

        n_days = 30 if tf in ['1m', '5m'] else 365

        generator = MarketDataGenerator(
            initial_price=30000,
            volatility=0.025,
            seed=hash(symbol + tf) % 10000
        )

        pattern = patterns.get(tf, 'random')

        df = generator.generate_ohlcv(
            n_days=n_days,
            timeframe=tf,
            trend=pattern
        )

        datasets[tf] = df

    return datasets


# Example usage
if __name__ == '__main__':
    generator = MarketDataGenerator(initial_price=30000, seed=42)

    patterns = ['trending', 'ranging', 'volatile', 'bull_flag']
    for pattern in patterns:
        df = generator.generate_ohlcv(n_days=100, timeframe='1d', trend=pattern)
        print(f"\n{pattern.upper()} Market:")
        print(f"  Start: ${df['close'].iloc[0]:.2f}")
        print(f"  End:   ${df['close'].iloc[-1]:.2f}")
        print(f"  High:  ${df['high'].max():.2f}")
        print(f"  Low:   ${df['low'].min():.2f}")
