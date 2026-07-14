"""
Data Download Script - Historical and Real-time Data Collection
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sources.binance_client import BinanceClient
from data.sources.websocket_scraper import RealTimeScraper
from data.storage.database import Database
from data.features.technical import TechnicalIndicators


def download_historical_data(
    symbol: str,
    timeframe: str,
    start_date: datetime,
    end_date: datetime,
    save_to_db: bool = True,
    save_to_csv: bool = False,
    output_dir: str = "data"
) -> pd.DataFrame:
    """
    Download historical OHLCV data from Binance.

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        timeframe: Timeframe (e.g., '1h', '1d')
        start_date: Start date
        end_date: End date
        save_to_db: Save to SQLite database
        save_to_csv: Save to CSV file
        output_dir: Output directory for CSV

    Returns:
        DataFrame with OHLCV data
    """
    logger.info(f"Downloading {symbol} {timeframe} from {start_date} to {end_date}")

    # Initialize Binance client
    client = BinanceClient()

    # Fetch historical data
    df = client.fetch_historical_ohlcv_sync(
        symbol=symbol,
        timeframe=timeframe,
        start_date=start_date,
        end_date=end_date,
        months_per_request=12
    )

    if df.empty:
        logger.error("No data fetched")
        return df

    logger.info(f"Downloaded {len(df)} candles")

    # Save to database
    if save_to_db:
        db = Database()
        db.insert_ohlcv(symbol, timeframe, df)
        logger.info(f"Saved to database")

    # Save to CSV
    if save_to_csv:
        output_path = Path(output_dir) / f"{symbol}_{timeframe}.csv"
        df.to_csv(output_path)
        logger.info(f"Saved to {output_path}")

    return df


def download_multiple_symbols(
    symbols: list,
    timeframe: str,
    start_date: datetime,
    end_date: datetime,
    save_to_db: bool = True
) -> dict:
    """
    Download historical data for multiple symbols.

    Args:
        symbols: List of trading pair symbols
        timeframe: Timeframe
        start_date: Start date
        end_date: End date
        save_to_db: Save to database

    Returns:
        Dict mapping symbol to DataFrame
    """
    results = {}

    client = BinanceClient()

    for symbol in symbols:
        try:
            logger.info(f"Downloading {symbol}...")

            df = client.fetch_historical_ohlcv_sync(
                symbol=symbol,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date
            )

            if not df.empty and save_to_db:
                db = Database()
                db.insert_ohlcv(symbol, timeframe, df)

            results[symbol] = df
            logger.info(f"Completed {symbol}: {len(df)} candles")

        except Exception as e:
            logger.error(f"Error downloading {symbol}: {e}")
            results[symbol] = pd.DataFrame()

    return results


def calculate_and_save_indicators(
    symbol: str,
    timeframe: str,
    db: Database = None
) -> pd.DataFrame:
    """
    Calculate technical indicators and save to database.

    Args:
        symbol: Trading pair symbol
        timeframe: Timeframe
        db: Database instance

    Returns:
        DataFrame with indicators
    """
    if db is None:
        db = Database()

    # Load data from database
    df = db.get_ohlcv(symbol, timeframe)

    if df.empty:
        logger.error(f"No data found for {symbol} {timeframe}")
        return df

    logger.info(f"Calculating indicators for {symbol} {timeframe}")

    # Calculate indicators
    ti = TechnicalIndicators(df)

    # Common indicators
    indicators = {
        'sma_20': ti.sma('close', 20),
        'sma_50': ti.sma('close', 50),
        'sma_200': ti.sma('close', 200),
        'ema_12': ti.ema('close', 12),
        'ema_26': ti.ema('close', 26),
        'rsi_14': ti.rsi('close', 14),
        'atr_14': ti.atr(14)
    }

    macd, signal, hist = ti.macd()
    indicators['macd'] = macd
    indicators['macd_signal'] = signal
    indicators['macd_hist'] = hist

    bb_upper, bb_middle, bb_lower = ti.bollinger_bands()
    indicators['bb_upper'] = bb_upper
    indicators['bb_middle'] = bb_middle
    indicators['bb_lower'] = bb_lower

    # Save to database
    for idx in df.index:
        row_indicators = {k: v.get(idx, None) for k, v in indicators.items()}
        db.insert_indicators(
            symbol=symbol,
            timeframe=timeframe,
            timestamp=idx.isoformat(),
            indicators=row_indicators
        )

    logger.info(f"Saved indicators to database")

    # Combine with OHLCV
    for name, values in indicators.items():
        df[name] = values

    return df


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Download cryptocurrency data')

    parser.add_argument(
        '--symbol', '-s',
        type=str,
        default='BTCUSDT',
        help='Trading pair symbol (default: BTCUSDT)'
    )

    parser.add_argument(
        '--timeframe', '-t',
        type=str,
        default='1h',
        help='Timeframe (default: 1h)'
    )

    parser.add_argument(
        '--start-date',
        type=str,
        default=None,
        help='Start date (YYYY-MM-DD). Default: 2 years ago'
    )

    parser.add_argument(
        '--end-date',
        type=str,
        default=None,
        help='End date (YYYY-MM-DD). Default: now'
    )

    parser.add_argument(
        '--indicators', '-i',
        action='store_true',
        help='Calculate and save technical indicators'
    )

    parser.add_argument(
        '--symbols-file',
        type=str,
        help='Path to file with list of symbols (one per line)'
    )

    parser.add_argument(
        '--csv',
        action='store_true',
        help='Save to CSV file'
    )

    args = parser.parse_args()

    # Parse dates
    end_date = datetime.now()
    if args.end_date:
        end_date = datetime.strptime(args.end_date, '%Y-%m-%d')

    start_date = datetime.now() - timedelta(days=730)  # 2 years
    if args.start_date:
        start_date = datetime.strptime(args.start_date, '%Y-%m-%d')

    # Single symbol or multiple
    if args.symbols_file:
        with open(args.symbols_file, 'r') as f:
            symbols = [line.strip() for line in f if line.strip()]

        logger.info(f"Downloading {len(symbols)} symbols")
        results = download_multiple_symbols(
            symbols=symbols,
            timeframe=args.timeframe,
            start_date=start_date,
            end_date=end_date
        )

        logger.info(f"Completed downloading {len(results)} symbols")

    else:
        df = download_historical_data(
            symbol=args.symbol,
            timeframe=args.timeframe,
            start_date=start_date,
            end_date=end_date,
            save_to_csv=args.csv
        )

        logger.info(f"Downloaded {len(df)} candles for {args.symbol}")

    # Calculate indicators if requested
    if args.indicators:
        logger.info("Calculating technical indicators...")
        df_with_indicators = calculate_and_save_indicators(
            symbol=args.symbol,
            timeframe=args.timeframe
        )
        logger.info(f"Calculated indicators. Total columns: {len(df_with_indicators.columns)}")

    logger.info("Done!")


if __name__ == '__main__':
    main()
