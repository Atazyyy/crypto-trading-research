"""
Binance API Client - Real-time and Historical Data Access
"""

import asyncio
import time
from typing import Optional, List, Dict, Any, Callable
from datetime import datetime, timedelta
from collections import deque
import pandas as pd
from loguru import logger

import ccxt
from binance.client import Client
from binance.streams import ThreadedWebsocketManager
from binance.enums import FuturesType

from core.config import config, Timeframe
from core.logger import data_logger


class BinanceClient:
    """
    Comprehensive Binance API client for trading research.
    Supports both spot and futures markets with WebSocket streaming.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = False
    ):
        """
        Initialize Binance client.

        Args:
            api_key: Binance API key (optional for public endpoints)
            api_secret: Binance API secret (optional for public endpoints)
            testnet: Use Binance testnet
        """
        self.api_key = api_key or config.api.binance_api_key
        self.api_secret = api_secret or config.api.binance_api_secret
        self.testnet = testnet

        # Initialize CCXT for unified API
        self.exchange = ccxt.binance({
            'apiKey': self.api_key,
            'secret': self.api_secret,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'spot',
            }
        })

        # Initialize official Binance client for advanced features
        self.client = None
        if self.api_key and self.api_secret:
            self.client = Client(self.api_key, self.api_secret)

        # WebSocket manager
        self.twm = None
        self.websocket_streams = {}

        # Data buffers
        self.kline_buffers: Dict[str, Dict[str, deque]] = {}
        self.trade_buffers: Dict[str, deque] = {}
        self.orderbook_buffers: Dict[str, Dict[str, deque]] = {}

        data_logger.info(f"BinanceClient initialized (testnet={testnet})")

    # =========================================================================
    # HISTORICAL DATA METHODS
    # =========================================================================

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[int] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch OHLCV (candlestick) data from Binance.

        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            timeframe: Timeframe (e.g., '1m', '5m', '1h', '1d')
            since: Start time in milliseconds (optional)
            limit: Maximum number of candles to fetch (max 1000)

        Returns:
            DataFrame with OHLCV data
        """
        try:
            ohlcv = await self.exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=since,
                limit=limit
            )

            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)

            data_logger.debug(f"Fetched {len(df)} candles for {symbol} {timeframe}")
            return df

        except Exception as e:
            data_logger.error(f"Error fetching OHLCV for {symbol}: {e}")
            return pd.DataFrame()

    def fetch_ohlcv_sync(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[int] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """Synchronous version of fetch_ohlcv"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=since,
                limit=limit
            )

            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)

            return df

        except Exception as e:
            data_logger.error(f"Error fetching OHLCV for {symbol}: {e}")
            return pd.DataFrame()

    async def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        months_per_request: int = 12
    ) -> pd.DataFrame:
        """
        Fetch extended historical OHLCV data by making multiple requests.

        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe
            start_date: Start date (defaults to 5 years ago)
            end_date: End date (defaults to now)
            months_per_request: Months of data per API request

        Returns:
            DataFrame with complete historical OHLCV data
        """
        # Set default dates
        end_date = end_date or datetime.now()
        start_date = start_date or (datetime.now() - timedelta(days=365*5))

        # Convert to milliseconds
        since = int(start_date.timestamp() * 1000)
        end_ms = int(end_date.timestamp() * 1000)

        all_ohlcv = []
        current_since = since

        while current_since < end_ms:
            # Calculate end of this chunk
            chunk_end = min(
                current_since + (months_per_request * 30 * 24 * 60 * 60 * 1000),
                end_ms
            )

            try:
                ohlcv = await self.exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    since=current_since,
                    limit=1000
                )

                if not ohlcv:
                    break

                # Filter to chunk end
                ohlcv = [candle for candle in ohlcv if candle[0] <= chunk_end]

                all_ohlcv.extend(ohlcv)

                # Move to next chunk
                current_since = ohlcv[-1][0] + 1

                data_logger.info(
                    f"Fetched {len(ohlcv)} candles for {symbol} "
                    f"(total: {len(all_ohlcv)})"
                )

                # Rate limiting
                await asyncio.sleep(0.5)

            except Exception as e:
                data_logger.error(f"Error in historical fetch: {e}")
                break

        # Create DataFrame
        if all_ohlcv:
            df = pd.DataFrame(
                all_ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            df = df.drop_duplicates()
            df = df.sort_index()

            data_logger.info(
                f"Total historical data: {len(df)} candles for {symbol} {timeframe}"
            )
            return df

        return pd.DataFrame()

    def fetch_historical_ohlcv_sync(
        self,
        symbol: str,
        timeframe: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        months_per_request: int = 12
    ) -> pd.DataFrame:
        """Synchronous version of fetch_historical_ohlcv"""
        # Set default dates
        end_date = end_date or datetime.now()
        start_date = start_date or (datetime.now() - timedelta(days=365*5))

        # Convert to milliseconds
        since = int(start_date.timestamp() * 1000)
        end_ms = int(end_date.timestamp() * 1000)

        all_ohlcv = []
        current_since = since

        while current_since < end_ms:
            chunk_end = min(
                current_since + (months_per_request * 30 * 24 * 60 * 60 * 1000),
                end_ms
            )

            try:
                ohlcv = self.exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    since=current_since,
                    limit=1000
                )

                if not ohlcv:
                    break

                ohlcv = [candle for candle in ohlcv if candle[0] <= chunk_end]
                all_ohlcv.extend(ohlcv)
                current_since = ohlcv[-1][0] + 1

                time.sleep(0.5)

            except Exception as e:
                data_logger.error(f"Error in historical fetch: {e}")
                break

        if all_ohlcv:
            df = pd.DataFrame(
                all_ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            df = df.drop_duplicates().sort_index()
            return df

        return pd.DataFrame()

    # =========================================================================
    # WEBSOCKET STREAMING METHODS
    # =========================================================================

    def start_kline_stream(
        self,
        symbol: str,
        timeframe: str,
        callback: Callable[[Dict[str, Any]], None],
        buffer_size: int = 100
    ) -> str:
        """
        Start WebSocket stream for kline (candlestick) data.

        Args:
            symbol: Trading pair symbol (e.g., 'btcusdt')
            timeframe: Timeframe (e.g., '1m', '5m')
            callback: Callback function for new kline data
            buffer_size: Size of the kline buffer

        Returns:
            Stream ID
        """
        symbol_lower = symbol.lower()
        stream_name = f"{symbol_lower}_{timeframe}"

        # Initialize buffer
        if symbol not in self.kline_buffers:
            self.kline_buffers[symbol] = {}
        self.kline_buffers[symbol][timeframe] = deque(maxlen=buffer_size)

        def handle_kline(msg: Dict[str, Any]):
            """Handle incoming kline message"""
            if msg.get('e') == 'kline':
                kline = msg['k']

                data = {
                    'symbol': kline['s'],
                    'timeframe': kline['i'],
                    'timestamp': pd.to_datetime(kline['t'], unit='ms'),
                    'open': float(kline['o']),
                    'high': float(kline['h']),
                    'low': float(kline['l']),
                    'close': float(kline['c']),
                    'volume': float(kline['v']),
                    'is_closed': kline['x']
                }

                # Add to buffer
                if symbol in self.kline_buffers:
                    if timeframe in self.kline_buffers[symbol]:
                        self.kline_buffers[symbol][timeframe].append(data)

                callback(data)

        # Initialize TWM if not exists
        if self.twm is None:
            self.twm = ThreadedWebsocketManager()

        # Start stream
        conn_key = self.twm.start_kline_socket(
            symbol=symbol,
            callback=handle_kline,
            interval=timeframe,
            futures_type=FuturesType.USE_STANDARD  # or FuturesType.USE_PERPETUAL
        )

        self.websocket_streams[stream_name] = conn_key
        data_logger.info(f"Started kline stream: {stream_name}")

        return stream_name

    def start_trade_stream(
        self,
        symbol: str,
        callback: Callable[[Dict[str, Any]], None],
        buffer_size: int = 1000
    ) -> str:
        """
        Start WebSocket stream for trade data.

        Args:
            symbol: Trading pair symbol (e.g., 'btcusdt')
            callback: Callback function for new trade data
            buffer_size: Size of the trade buffer

        Returns:
            Stream ID
        """
        symbol_lower = symbol.lower()

        # Initialize buffer
        self.trade_buffers[symbol] = deque(maxlen=buffer_size)

        def handle_trade(msg: Dict[str, Any]):
            """Handle incoming trade message"""
            if msg.get('e') == 'trade':
                data = {
                    'symbol': msg['s'],
                    'timestamp': pd.to_datetime(msg['T'], unit='ms'),
                    'price': float(msg['p']),
                    'quantity': float(msg['q']),
                    'is_buyer_maker': msg['m'],
                    'trade_id': msg['t']
                }

                self.trade_buffers[symbol].append(data)
                callback(data)

        if self.twm is None:
            self.twm = ThreadedWebsocketManager()

        conn_key = self.twm.start_trade_socket(
            symbol=symbol,
            callback=handle_trade
        )

        self.websocket_streams[f"{symbol_lower}_trade"] = conn_key
        data_logger.info(f"Started trade stream: {symbol_lower}_trade")

        return f"{symbol_lower}_trade"

    def start_orderbook_stream(
        self,
        symbol: str,
        callback: Callable[[Dict[str, Any]], None],
        depth: int = 100,
        buffer_size: int = 100
    ) -> str:
        """
        Start WebSocket stream for order book data.

        Args:
            symbol: Trading pair symbol
            callback: Callback function for order book updates
            depth: Depth of order book (10, 20, 50, 100, 500, 1000)
            buffer_size: Size of the orderbook buffer

        Returns:
            Stream ID
        """
        symbol_lower = symbol.lower()

        # Initialize buffer
        self.orderbook_buffers[symbol] = {
            'bids': deque(maxlen=buffer_size),
            'asks': deque(maxlen=buffer_size)
        }

        def handle_orderbook(msg: Dict[str, Any]):
            """Handle incoming orderbook message"""
            if msg.get('e') == 'depthUpdate':
                data = {
                    'symbol': msg['s'],
                    'timestamp': pd.to_datetime(msg['E'], unit='ms'),
                    'bids': [[float(p), float(q)] for p, q in msg['b']],
                    'asks': [[float(p), float(q)] for p, q in msg['a']]
                }

                self.orderbook_buffers[symbol]['bids'].append(data['bids'])
                self.orderbook_buffers[symbol]['asks'].append(data['asks'])
                callback(data)

        if self.twm is None:
            self.twm = ThreadedWebsocketManager()

        conn_key = self.twm.start_depth_socket(
            symbol=symbol,
            callback=handle_orderbook,
            depth=depth
        )

        self.websocket_streams[f"{symbol_lower}_orderbook"] = conn_key
        data_logger.info(f"Started orderbook stream: {symbol_lower}_orderbook")

        return f"{symbol_lower}_orderbook"

    def start_multiplex_stream(
        self,
        streams: List[Dict[str, str]],
        callback: Callable[[Dict[str, Any]], None]
    ) -> str:
        """
        Start combined WebSocket stream for multiple symbols/timeframes.

        Args:
            streams: List of stream definitions
                    [{'type': 'kline', 'symbol': 'btcusdt', 'timeframe': '1m'}, ...]
            callback: Callback function for messages

        Returns:
            Stream ID
        """
        if self.twm is None:
            self.twm = ThreadedWebsocketManager()

        def handle_message(msg: Dict[str, Any]):
            callback(msg)

        # Build stream list
        stream_list = []
        for stream in streams:
            if stream['type'] == 'kline':
                stream_list.append(f"{stream['symbol'].lower()}_{stream['timeframe']}@kline")
            elif stream['type'] == 'trade':
                stream_list.append(f"{stream['symbol'].lower()}@trade")
            elif stream['type'] == 'orderbook':
                stream_list.append(f"{stream['symbol'].lower()}@depth20@100ms")

        # Start combined stream
        conn_key = self.twm.start_multiplex_socket(
            streams=stream_list,
            callback=handle_message
        )

        data_logger.info(f"Started multiplex stream with {len(streams)} streams")
        return conn_key

    def stop_stream(self, stream_name: str) -> None:
        """Stop a WebSocket stream"""
        if self.twm and stream_name in self.websocket_streams:
            self.twm.stop_socket(self.websocket_streams[stream_name])
            del self.websocket_streams[stream_name]
            data_logger.info(f"Stopped stream: {stream_name}")

    def stop_all_streams(self) -> None:
        """Stop all WebSocket streams"""
        if self.twm:
            self.twm.stop()
            self.twm = None
            self.websocket_streams.clear()
            data_logger.info("Stopped all WebSocket streams")

    def get_buffer(self, symbol: str, timeframe: Optional[str] = None) -> deque:
        """Get current data buffer"""
        if timeframe:
            return self.kline_buffers.get(symbol, {}).get(timeframe, deque())
        return self.trade_buffers.get(symbol, deque())

    # =========================================================================
    # MARKET DATA METHODS
    # =========================================================================

    async def get_ticker(self, symbol: str) -> Dict[str, Any]:
        """Get current ticker for a symbol"""
        try:
            return await self.exchange.fetch_ticker(symbol)
        except Exception as e:
            data_logger.error(f"Error fetching ticker: {e}")
            return {}

    async def get_orderbook(
        self,
        symbol: str,
        limit: int = 100
    ) -> Dict[str, Any]:
        """Get current orderbook"""
        try:
            return await self.exchange.fetch_order_book(symbol, limit)
        except Exception as e:
            data_logger.error(f"Error fetching orderbook: {e}")
            return {'bids': [], 'asks': []}

    async def get_recent_trades(self, symbol: str, limit: int = 100) -> List[Dict]:
        """Get recent trades"""
        try:
            return await self.exchange.fetch_trades(symbol, limit=limit)
        except Exception as e:
            data_logger.error(f"Error fetching trades: {e}")
            return []

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def convert_timeframe(self, timeframe: str) -> str:
        """Convert timeframe string to Binance format"""
        mapping = {
            '1m': '1m', '5m': '5m', '15m': '15m', '30m': '30m',
            '1h': '1h', '4h': '4h', '1d': '1d', '3d': '3d',
            '1w': '1w', '1M': '1M'
        }
        return mapping.get(timeframe, timeframe)

    def __del__(self):
        """Cleanup on deletion"""
        self.stop_all_streams()


# Singleton instance
binance_client: Optional[BinanceClient] = None


def get_binance_client(
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    testnet: bool = False
) -> BinanceClient:
    """Get or create Binance client singleton"""
    global binance_client
    if binance_client is None:
        binance_client = BinanceClient(api_key, api_secret, testnet)
    return binance_client
