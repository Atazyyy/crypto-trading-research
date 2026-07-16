"""
Simple Data Downloader - Using CCXT only
Downloads historical OHLCV data from Binance
"""

import sys
import time
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import ccxt


def download_symbol(
    symbol: str,
    timeframe: str = '1d',
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    output_dir: str = 'data'
) -> pd.DataFrame:
    """
    Download historical OHLCV data for a symbol.

    Args:
        symbol: Trading pair (e.g., 'BTC/USDT')
        timeframe: Timeframe (e.g., '1d', '4h', '1h')
        start_date: Start date
        end_date: End date
        output_dir: Output directory

    Returns:
        DataFrame with OHLCV data
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=730)  # 2 years
    if end_date is None:
        end_date = datetime.now()

    print(f"\n{'='*60}")
    print(f"  Downloading {symbol} ({timeframe})")
    print(f"  Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    print(f"{'='*60}")

    # Initialize exchange
    exchange = ccxt.binance({'enableRateLimit': True})

    # Convert dates to milliseconds
    since = int(start_date.timestamp() * 1000)
    end_ms = int(end_date.timestamp() * 1000)

    all_candles = []
    current_since = since

    while current_since < end_ms:
        try:
            # Fetch candles
            candles = exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=current_since,
                limit=1000
            )

            if not candles:
                break

            # Filter to date range
            candles = [c for c in candles if c[0] <= end_ms]

            if not candles:
                break

            all_candles.extend(candles)

            # Move to next batch
            current_since = candles[-1][0] + 1

            print(f"  Fetched {len(candles)} candles (total: {len(all_candles)})")

            # Rate limit
            time.sleep(0.5)

        except Exception as e:
            print(f"  Error: {e}")
            time.sleep(2)

    if not all_candles:
        print(f"  No data downloaded for {symbol}")
        return pd.DataFrame()

    # Create DataFrame
    df = pd.DataFrame(
        all_candles,
        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
    )
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df = df.drop_duplicates().sort_index()

    # Save to CSV
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert symbol format for filename (BTC/USDT -> BTCUSDT)
    symbol_clean = symbol.replace('/', '').replace('-', '')
    output_path = output_dir / f"{symbol_clean}_{timeframe}.csv"
    df.to_csv(output_path)

    print(f"\n  ✅ Saved {len(df)} candles to {output_path}")

    return df


def main():
    """Main entry point"""
    # Symbols to download
    symbols = [
        ('BTC/USDT', '1d'),
        ('ETH/USDT', '1d'),
        ('SOL/USDT', '1d'),
        ('DOGE/USDT', '1d'),
        ('BNB/USDT', '1d'),
    ]

    start_date = datetime(2022, 1, 1)
    end_date = datetime.now()

    print("\n" + "="*60)
    print("  CRYPTO DATA DOWNLOADER")
    print("  Multi-Symbol Historical Data Collection")
    print("="*60)
    print(f"\n  Start Date: {start_date.strftime('%Y-%m-%d')}")
    print(f"  End Date: {end_date.strftime('%Y-%m-%d')}")
    print(f"  Symbols: {len(symbols)}")
    print(f"  Timeframe: Daily (1d)")

    results = {}

    for symbol, timeframe in symbols:
        try:
            df = download_symbol(
                symbol=symbol,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date,
                output_dir='data'
            )
            results[symbol] = len(df)
        except Exception as e:
            print(f"\n  ❌ Failed to download {symbol}: {e}")
            results[symbol] = 0

    # Summary
    print(f"\n{'='*60}")
    print("  DOWNLOAD SUMMARY")
    print(f"{'='*60}")

    for symbol, count in results.items():
        status = "✅" if count > 0 else "❌"
        print(f"  {status} {symbol}: {count} candles")

    total = sum(results.values())
    print(f"\n  Total: {total} candles downloaded")

    print(f"\n  Data saved to: data/*.csv")
    print(f"\n{'='*60}\n")


if __name__ == '__main__':
    main()
