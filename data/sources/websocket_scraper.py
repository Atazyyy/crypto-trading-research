"""
Real-time WebSocket Data Scraper for Multiple Exchanges
Supports Binance, Coinbase, Kraken, and more via CCXT
"""

import asyncio
import json
import time
from typing import Dict, Any, List, Optional, Callable, Set
from datetime import datetime
from dataclasses import dataclass, field
from collections import defaultdict
import pandas as pd
from loguru import logger

import ccxt
import websockets
import aiohttp

from core.config import config, Timeframe
from core.logger import data_logger


@dataclass
class StreamConfig:
    """Configuration for a data stream"""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    channel: str = "kline"  # kline, trade, orderbook, ticker
    timeframe: str = "1m"
    buffer_size: int = 1000
    parse_format: str = "dataframe"  # dataframe, dict, raw


@dataclass
class ScrapeResult:
    """Result from scraping operation"""
    exchange: str
    symbol: str
    channel: str
    data: Any
    timestamp: datetime
    error: Optional[str] = None


class RealTimeScraper:
    """
    High-performance real-time data scraper supporting multiple exchanges.
    Designed for low-latency streaming with buffering and batch processing.
    """

    def __init__(
        self,
        exchanges: Optional[List[str]] = None,
        buffer_size: int = 1000
    ):
        """
        Initialize the scraper.

        Args:
            exchanges: List of exchange IDs to support (default: all major)
            buffer_size: Default buffer size for streams
        """
        self.exchanges = exchanges or ['binance', 'coinbase', 'kraken']
        self.buffer_size = buffer_size

        # Initialize CCXT exchanges
        self.ccxt_exchanges: Dict[str, ccxt.Exchange] = {}
        self._init_exchanges()

        # Stream management
        self.active_streams: Dict[str, Any] = {}
        self.data_buffers: Dict[str, List[Any]] = defaultdict(list)
        self.callbacks: Dict[str, Callable] = {}

        # WebSocket connections
        self.ws_connections: Dict[str, websockets.WebSocketClientProtocol] = {}
        self.ws_urls: Dict[str, str] = {
            'binance': 'wss://stream.binance.com:9443/ws',
            'binance_futures': 'wss://fstream.binance.com/ws',
            'coinbase': 'wss://ws-feed.exchange.coinbase.com',
            'kraken': 'wss://ws.kraken.com',
            'bybit': 'wss://stream.bybit.com/v5/public/spot',
            'okx': 'wss://ws.okx.com:8443/ws/v5/public'
        }

        # Control flags
        self._running = False
        self._tasks: List[asyncio.Task] = []

        data_logger.info(f"RealTimeScraper initialized for {self.exchanges}")

    def _init_exchanges(self):
        """Initialize CCXT exchange instances"""
        for exchange_id in self.exchanges:
            try:
                self.ccxt_exchanges[exchange_id] = getattr(ccxt, exchange_id)({
                    'enableRateLimit': True,
                    'options': {'defaultType': 'spot'}
                })
                data_logger.debug(f"Initialized {exchange_id}")
            except Exception as e:
                data_logger.error(f"Failed to init {exchange_id}: {e}")

    # =========================================================================
    # STREAM MANAGEMENT
    # =========================================================================

    def add_stream(
        self,
        stream_id: str,
        exchange: str,
        symbol: str,
        channel: str,
        timeframe: str = "1m",
        callback: Optional[Callable] = None
    ) -> None:
        """
        Add a new data stream to monitor.

        Args:
            stream_id: Unique identifier for this stream
            exchange: Exchange ID
            symbol: Trading pair symbol
            channel: Data channel (kline, trade, orderbook)
            timeframe: Timeframe for kline data
            callback: Function to call when data arrives
        """
        stream_config = StreamConfig(
            exchange=exchange,
            symbol=symbol,
            channel=channel,
            timeframe=timeframe
        )

        self.active_streams[stream_id] = stream_config
        self.data_buffers[stream_id] = []

        if callback:
            self.callbacks[stream_id] = callback

        data_logger.info(f"Added stream: {stream_id}")

    def remove_stream(self, stream_id: str) -> None:
        """Remove a data stream"""
        if stream_id in self.active_streams:
            del self.active_streams[stream_id]
        if stream_id in self.data_buffers:
            del self.data_buffers[stream_id]
        if stream_id in self.callbacks:
            del self.callbacks[stream_id]
        data_logger.info(f"Removed stream: {stream_id}")

    # =========================================================================
    # BINANCE STREAMS (Primary Implementation)
    # =========================================================================

    async def start_binance_kline_stream(
        self,
        symbol: str,
        timeframe: str = "1m",
        buffer_size: int = 1000
    ) -> asyncio.Queue:
        """
        Start Binance WebSocket stream for kline/candlestick data.

        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            timeframe: Timeframe (e.g., '1m', '5m')
            buffer_size: Size of internal buffer

        Returns:
            asyncio.Queue with incoming kline data
        """
        queue = asyncio.Queue(maxsize=buffer_size)

        symbol_lower = symbol.lower()
        stream_name = f"{symbol_lower}_{timeframe}@kline_100ms"
        ws_url = f"{self.ws_urls['binance']}/{stream_name}"

        async def connect():
            nonlocal queue
            retry_count = 0
            max_retries = 10

            while self._running and retry_count < max_retries:
                try:
                    async with websockets.connect(ws_url) as ws:
                        data_logger.info(f"Connected to Binance kline stream: {symbol}")

                        while self._running:
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=30)

                                if self._running:
                                    data = json.loads(msg)
                                    if data.get('e') == 'kline':
                                        kline = data['k']
                                        candle = {
                                            'symbol': kline['s'],
                                            'timeframe': kline['i'],
                                            'timestamp': pd.to_datetime(
                                                kline['t'], unit='ms'
                                            ),
                                            'open': float(kline['o']),
                                            'high': float(kline['h']),
                                            'low': float(kline['l']),
                                            'close': float(kline['c']),
                                            'volume': float(kline['v']),
                                            'quote_volume': float(kline['q']),
                                            'trades': kline['n'],
                                            'is_closed': kline['x'],
                                            'is_final': kline['x']
                                        }

                                        # Store in buffer
                                        buffer_key = f"binance_{symbol}_{timeframe}"
                                        self.data_buffers[buffer_key].append(candle)

                                        # Keep buffer size
                                        if len(self.data_buffers[buffer_key]) > buffer_size:
                                            self.data_buffers[buffer_key].pop(0)

                                        await queue.put(candle)

                            except asyncio.TimeoutError:
                                # Ping to keep alive
                                continue
                            except Exception as e:
                                data_logger.error(f"Stream error: {e}")
                                break

                except Exception as e:
                    retry_count += 1
                    data_logger.warning(
                        f"Binance stream error, retry {retry_count}/{max_retries}: {e}"
                    )
                    await asyncio.sleep(min(2 ** retry_count, 60))

            data_logger.error(f"Binance stream stopped after {max_retries} retries")

        task = asyncio.create_task(connect())
        self._tasks.append(task)

        return queue

    async def start_binance_trade_stream(
        self,
        symbol: str,
        buffer_size: int = 5000
    ) -> asyncio.Queue:
        """
        Start Binance WebSocket stream for individual trades.

        Args:
            symbol: Trading pair
            buffer_size: Size of internal buffer

        Returns:
            asyncio.Queue with incoming trade data
        """
        queue = asyncio.Queue(maxsize=buffer_size)

        symbol_lower = symbol.lower()
        stream_name = f"{symbol_lower}@trade"
        ws_url = f"{self.ws_urls['binance']}/{stream_name}"

        async def connect():
            nonlocal queue
            retry_count = 0

            while self._running and retry_count < 10:
                try:
                    async with websockets.connect(ws_url) as ws:
                        data_logger.info(f"Connected to Binance trade stream: {symbol}")

                        while self._running:
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=30)

                                if self._running:
                                    data = json.loads(msg)
                                    if data.get('e') == 'trade':
                                        trade = {
                                            'symbol': data['s'],
                                            'timestamp': pd.to_datetime(
                                                data['T'], unit='ms'
                                            ),
                                            'price': float(data['p']),
                                            'quantity': float(data['q']),
                                            'quote_volume': float(data['q']) * float(data['p']),
                                            'is_buyer_maker': data['m'],
                                            'trade_id': data['t']
                                        }

                                        buffer_key = f"binance_{symbol}_trades"
                                        self.data_buffers[buffer_key].append(trade)

                                        if len(self.data_buffers[buffer_key]) > buffer_size:
                                            self.data_buffers[buffer_key].pop(0)

                                        await queue.put(trade)

                            except asyncio.TimeoutError:
                                continue
                            except Exception as e:
                                data_logger.error(f"Trade stream error: {e}")
                                break

                except Exception as e:
                    retry_count += 1
                    data_logger.warning(f"Trade stream retry {retry_count}: {e}")
                    await asyncio.sleep(min(2 ** retry_count, 60))

        task = asyncio.create_task(connect())
        self._tasks.append(task)

        return queue

    async def start_binance_orderbook_stream(
        self,
        symbol: str,
        depth: int = 100,
        buffer_size: int = 100
    ) -> asyncio.Queue:
        """
        Start Binance WebSocket stream for order book data.

        Args:
            symbol: Trading pair
            depth: Order book depth (10, 20, 50, 100, 500, 1000)
            buffer_size: Size of internal buffer

        Returns:
            asyncio.Queue with order book snapshots
        """
        queue = asyncio.Queue(maxsize=buffer_size)

        symbol_lower = symbol.lower()
        stream_name = f"{symbol_lower}@depth{depth}@100ms"
        ws_url = f"{self.ws_urls['binance']}/{stream_name}"

        async def connect():
            nonlocal queue
            retry_count = 0

            while self._running and retry_count < 10:
                try:
                    async with websockets.connect(ws_url) as ws:
                        data_logger.info(f"Connected to Binance orderbook stream: {symbol}")

                        while self._running:
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=30)

                                if self._running:
                                    data = json.loads(msg)

                                    if 'bids' in data and 'asks' in data:
                                        orderbook = {
                                            'symbol': symbol,
                                            'timestamp': pd.to_datetime(
                                                data.get('E', data.get('lastUpdateId')),
                                                unit='ms'
                                            ) if isinstance(
                                                data.get('E'), int
                                            ) else datetime.now(),
                                            'bids': [[float(p), float(q)] for p, q in data['bids']],
                                            'asks': [[float(p), float(q)] for p, q in data['asks']],
                                            'last_update_id': data.get('lastUpdateId', 0)
                                        }

                                        buffer_key = f"binance_{symbol}_orderbook"
                                        self.data_buffers[buffer_key].append(orderbook)

                                        if len(self.data_buffers[buffer_key]) > buffer_size:
                                            self.data_buffers[buffer_key].pop(0)

                                        await queue.put(orderbook)

                            except asyncio.TimeoutError:
                                continue
                            except Exception as e:
                                data_logger.error(f"Orderbook stream error: {e}")
                                break

                except Exception as e:
                    retry_count += 1
                    data_logger.warning(f"Orderbook stream retry {retry_count}: {e}")
                    await asyncio.sleep(min(2 ** retry_count, 60))

        task = asyncio.create_task(connect())
        self._tasks.append(task)

        return queue

    async def start_binance_combined_stream(
        self,
        streams: List[Dict[str, str]]
    ) -> Dict[str, asyncio.Queue]:
        """
        Start combined Binance WebSocket stream for multiple data types.

        Args:
            streams: List of stream definitions
                    [{'symbol': 'BTCUSDT', 'type': 'kline', 'timeframe': '1m'}, ...]

        Returns:
            Dict mapping stream keys to their queues
        """
        queues = {}

        # Build combined stream URL
        stream_params = []
        for stream in streams:
            symbol = stream['symbol'].lower()
            stream_type = stream.get('type', 'kline')

            if stream_type == 'kline':
                timeframe = stream.get('timeframe', '1m')
                stream_params.append(f"{symbol}@{stream_type}_{timeframe}")
            elif stream_type == 'trade':
                stream_params.append(f"{symbol}@trade")
            elif stream_type == 'orderbook':
                depth = stream.get('depth', 100)
                stream_params.append(f"{symbol}@depth{depth}@100ms")
            elif stream_type == 'ticker':
                stream_params.append(f"{symbol}@ticker")

        ws_url = f"{self.ws_urls['binance']}/stream?streams={'/'.join(stream_params)}"

        # Create queues for each stream type
        for stream in streams:
            key = f"{stream['symbol']}_{stream.get('type', 'kline')}"
            queues[key] = asyncio.Queue(maxsize=1000)

        async def connect():
            retry_count = 0

            while self._running and retry_count < 10:
                try:
                    async with websockets.connect(ws_url) as ws:
                        data_logger.info(f"Connected to combined Binance stream")

                        while self._running:
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=30)

                                if self._running:
                                    data = json.loads(msg)

                                    # Handle combined stream format
                                    if 'stream' in data and 'data' in data:
                                        stream_name = data['stream']
                                        payload = data['data']

                                        # Route to appropriate queue
                                        for stream in streams:
                                            symbol = stream['symbol'].lower()
                                            stream_type = stream.get('type', 'kline')

                                            if symbol in stream_name:
                                                key = f"{stream['symbol']}_{stream_type}"
                                                if key in queues:
                                                    await queues[key].put(payload)
                                                break

                            except asyncio.TimeoutError:
                                continue
                            except Exception as e:
                                data_logger.error(f"Combined stream error: {e}")
                                break

                except Exception as e:
                    retry_count += 1
                    await asyncio.sleep(min(2 ** retry_count, 60))

        task = asyncio.create_task(connect())
        self._tasks.append(task)

        return queues

    # =========================================================================
    # COINBASE STREAM
    # =========================================================================

    async def start_coinbase_stream(
        self,
        symbol: str,
        channels: List[str] = ["ticker", "matches"]
    ) -> asyncio.Queue:
        """
        Start Coinbase WebSocket stream.

        Args:
            symbol: Trading pair (e.g., 'BTC-USD')
            channels: List of channels ('ticker', 'matches', 'level2')

        Returns:
            asyncio.Queue with incoming data
        """
        queue = asyncio.Queue()

        ws_url = self.ws_urls['coinbase']
        product_id = symbol

        async def connect():
            nonlocal queue

            while self._running:
                try:
                    async with websockets.connect(ws_url) as ws:
                        # Subscribe to channels
                        subscribe_msg = {
                            "type": "subscribe",
                            "product_ids": [product_id],
                            "channels": channels
                        }
                        await ws.send(json.dumps(subscribe_msg))

                        data_logger.info(f"Connected to Coinbase stream: {symbol}")

                        while self._running:
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=30)

                                if self._running:
                                    data = json.loads(msg)
                                    await queue.put(data)

                            except asyncio.TimeoutError:
                                continue
                            except Exception as e:
                                data_logger.error(f"Coinbase stream error: {e}")
                                break

                except Exception as e:
                    data_logger.warning(f"Coinbase reconnecting: {e}")
                    await asyncio.sleep(5)

        task = asyncio.create_task(connect())
        self._tasks.append(task)

        return queue

    # =========================================================================
    # STREAM CONTROL
    # =========================================================================

    async def start_all(self) -> None:
        """Start all registered streams"""
        self._running = True
        data_logger.info("Starting all streams...")

    async def stop_all(self) -> None:
        """Stop all streams gracefully"""
        self._running = False

        # Cancel all tasks
        for task in self._tasks:
            if not task.done():
                task.cancel()

        # Wait for tasks to complete
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        # Close WebSocket connections
        for ws in self.ws_connections.values():
            try:
                await ws.close()
            except:
                pass

        self._tasks.clear()
        self.ws_connections.clear()

        data_logger.info("All streams stopped")

    def get_buffer(self, stream_id: str) -> List[Any]:
        """Get current buffer for a stream"""
        return self.data_buffers.get(stream_id, [])

    def clear_buffer(self, stream_id: str) -> None:
        """Clear buffer for a stream"""
        if stream_id in self.data_buffers:
            self.data_buffers[stream_id].clear()

    # =========================================================================
    # BATCH PROCESSING
    # =========================================================================

    async def batch_fetch_ohlcv(
        self,
        symbols: List[str],
        timeframe: str = "1h",
        since: Optional[int] = None,
        limit: int = 1000
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV data for multiple symbols concurrently.

        Args:
            symbols: List of trading pair symbols
            timeframe: Timeframe for candles
            since: Start time in milliseconds
            limit: Number of candles per symbol

        Returns:
            Dict mapping symbol to DataFrame
        """
        async def fetch_one(symbol: str) -> tuple:
            try:
                exchange = self.ccxt_exchanges.get('binance')
                if exchange:
                    ohlcv = await asyncio.to_thread(
                        exchange.fetch_ohlcv,
                        symbol, timeframe, since, limit
                    )
                    if ohlcv:
                        df = pd.DataFrame(
                            ohlcv,
                            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
                        )
                        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                        df.set_index('timestamp', inplace=True)
                        return symbol, df
            except Exception as e:
                data_logger.error(f"Error fetching {symbol}: {e}")
            return symbol, pd.DataFrame()

        # Run all fetches concurrently
        results = await asyncio.gather(*[fetch_one(s) for s in symbols])

        return dict(results)

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def get_available_symbols(self, exchange: str = "binance") -> List[str]:
        """Get list of available trading pairs"""
        try:
            exchange = self.ccxt_exchanges.get(exchange)
            if exchange:
                markets = exchange.load_markets()
                return list(markets.keys())
        except Exception as e:
            data_logger.error(f"Error loading markets: {e}")
        return []

    async def health_check(self) -> Dict[str, bool]:
        """Check health of all connections"""
        health = {}

        for exchange_id, exchange in self.ccxt_exchanges.items():
            try:
                await asyncio.wait_for(
                    exchange.fetch_ticker('BTC/USDT'),
                    timeout=5
                )
                health[exchange_id] = True
            except:
                health[exchange_id] = False

        return health


# Global instance
scraper: Optional[RealTimeScraper] = None


def get_scraper() -> RealTimeScraper:
    """Get or create global scraper instance"""
    global scraper
    if scraper is None:
        scraper = RealTimeScraper()
    return scraper
