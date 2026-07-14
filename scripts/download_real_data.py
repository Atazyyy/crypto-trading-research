"""
Download Real Market Data from Binance
Fetch historical OHLCV data for backtesting
"""

import sys
from pathlib import Path
import pandas as pd
from datetime import datetime, timedelta
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

# Configure logging
logger.add("logs/download.log", rotation="10 MB", level="INFO")


def download_binance_data(
    symbol: str = "BTCUSDT",
    timeframe: str = "1h",
    start_date: datetime = None,
    end_date: datetime = None,
    save_csv: bool = True,
    save_parquet: bool = False  # Disabled by default
) -> pd.DataFrame:
    """
    Download historical OHLCV data from Binance.

    Args:
        symbol: Trading pair (e.g., 'BTCUSDT')
        timeframe: Interval (1m, 5m, 15m, 1h, 4h, 1d)
        start_date: Start date (defaults to 2 years ago)
        end_date: End date (defaults to now)
        save_csv: Save as CSV
        save_parquet: Save as Parquet

    Returns:
        DataFrame with OHLCV data
    """
    try:
        import ccxt
    except ImportError:
        logger.error("ccxt not installed. Run: pip install ccxt")
        return pd.DataFrame()

    # Default dates
    if end_date is None:
        end_date = datetime.now()
    if start_date is None:
        start_date = end_date - timedelta(days=730)  # ~2 years

    logger.info(f"Downloading {symbol} {timeframe} from {start_date} to {end_date}")

    # Initialize exchange
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'spot'}
    })

    # Convert to milliseconds
    since = int(start_date.timestamp() * 1000)
    end_ms = int(end_date.timestamp() * 1000)

    # Limit per request based on timeframe
    tf_limits = {
        '1m': 1440, '3m': 480, '5m': 1440, '15m': 960,
        '30m': 720, '1h': 720, '2h': 720, '4h': 720,
        '6h': 720, '8h': 720, '12h': 720, '1d': 365,
        '3d': 365, '1w': 520, '1M': 120
    }
    limit = tf_limits.get(timeframe, 1000)

    all_ohlcv = []
    current_since = since

    # Fetch in chunks
    while current_since < end_ms:
        try:
            ohlcv = exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=current_since,
                limit=limit
            )

            if not ohlcv:
                logger.warning(f"No data returned for {symbol}")
                break

            all_ohlcv.extend(ohlcv)

            # Move to next chunk
            last_timestamp = ohlcv[-1][0]
            current_since = last_timestamp + 1

            # Progress
            progress = (current_since - since) / (end_ms - since) * 100
            logger.info(f"Progress: {progress:.1f}% - {len(all_ohlcv)} candles")

            # Rate limit
            time.sleep(exchange.rateLimit / 1000)

        except Exception as e:
            logger.error(f"Error: {e}")
            time.sleep(5)

    if not all_ohlcv:
        logger.error("No data downloaded")
        return pd.DataFrame()

    # Create DataFrame
    df = pd.DataFrame(
        all_ohlcv,
        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
    )

    # Convert timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)

    # Remove duplicates
    df = df[~df.index.duplicated(keep='first')]

    # Sort
    df = df.sort_index()

    logger.info(f"Downloaded {len(df)} candles from {df.index[0]} to {df.index[-1]}")

    # Save files
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    if save_csv:
        csv_path = data_dir / f"{symbol}_{timeframe}.csv"
        df.to_csv(csv_path)
        logger.info(f"Saved to {csv_path}")

    if save_parquet:
        pq_path = data_dir / f"{symbol}_{timeframe}.parquet"
        df.to_parquet(pq_path, index=True)
        logger.info(f"Saved to {pq_path}")

    return df


def download_multiple_symbols(
    symbols: list = None,
    timeframe: str = "1d",
    days: int = 730
) -> dict:
    """Download data for multiple symbols."""
    if symbols is None:
        symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'ADAUSDT']

    results = {}

    for symbol in symbols:
        logger.info(f"\n{'='*50}\nDownloading {symbol}")
        try:
            df = download_binance_data(
                symbol=symbol,
                timeframe=timeframe,
                start_date=datetime.now() - timedelta(days=days)
            )
            results[symbol] = df
        except Exception as e:
            logger.error(f"Failed: {e}")
            results[symbol] = pd.DataFrame()
        time.sleep(1)

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Download Binance data')
    parser.add_argument('--symbol', '-s', default='BTCUSDT', help='Symbol')
    parser.add_argument('--timeframe', '-t', default='1d', help='Timeframe')
    parser.add_argument('--days', '-d', type=int, default=730, help='Days')
    parser.add_argument('--multiple', '-m', action='store_true', help='Multiple symbols')

    args = parser.parse_args()

    if args.multiple:
        symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'ADAUSDT']
        download_multiple_symbols(symbols, args.timeframe, args.days)
    else:
        df = download_binance_data(
            symbol=args.symbol,
            timeframe=args.timeframe,
            start_date=datetime.now() - timedelta(days=args.days)
        )

        if not df.empty:
            print(f"\nData Summary:")
            print(f"  Rows: {len(df)}")
            print(f"  Start: {df.index[0]}")
            print(f"  End: {df.index[-1]}")
            print(f"  Price: ${df['low'].min():.2f} - ${df['high'].max():.2f}")
