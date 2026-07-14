"""
REST API Data Fetcher - Historical and Real-time Data via HTTP
"""

import asyncio
import time
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from urllib.parse import urlencode
import pandas as pd
import requests
from loguru import logger

import ccxt

from core.config import config, Timeframe
from core.logger import data_logger


class RESTFetcher:
    """
    REST API fetcher for historical and real-time market data.
    Supports multiple exchanges with unified interface.
    """

    def __init__(self, exchange_id: str = "binance"):
        """
        Initialize REST fetcher.

        Args:
            exchange_id: Exchange ID (binance, coinbase, kraken, etc.)
        """
        self.exchange_id = exchange_id
        self.exchange = getattr(ccxt, exchange_id)({
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })

        self.base_urls = {
            'binance': 'https://api.binance.com',
            'binance_futures': 'https://fapi.binance.com',
            'coinbase': 'https://api.exchange.coinbase.com',
            'kraken': 'https://api.kraken.com',
            'bybit': 'https://api.bybit.com',
            'okx': 'https://www.okx.com'
        }

        self.rate_limit_delay = 0.1  # Delay between requests
        self.last_request_time = 0

        data_logger.info(f"RESTFetcher initialized for {exchange_id}")

    async def _rate_limit(self):
        """Enforce rate limiting"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit_delay:
            await asyncio.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()

    async def _request(
        self,
        endpoint: str,
        method: str = "GET",
        params: Optional[Dict] = None,
        headers: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Make HTTP request with rate limiting.

        Args:
            endpoint: API endpoint
            method: HTTP method
            params: Query parameters
            headers: HTTP headers

        Returns:
            Response data
        """
        await self._rate_limit()

        url = f"{self.base_urls.get(self.exchange_id, '')}{endpoint}"

        try:
            if method == "GET":
                response = requests.get(url, params=params, headers=headers, timeout=30)
            elif method == "POST":
                response = requests.post(url, json=params, headers=headers, timeout=30)
            else:
                raise ValueError(f"Unsupported method: {method}")

            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            data_logger.error(f"Request error: {e}")
            raise

    # =========================================================================
    # OHLCV DATA
    # =========================================================================

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        since: Optional[int] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch OHLCV (candlestick) data.

        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe
            since: Start time in milliseconds
            limit: Maximum candles to fetch

        Returns:
            DataFrame with OHLCV data
        """
        try:
            ohlcv = await asyncio.to_thread(
                self.exchange.fetch_ohlcv,
                symbol, timeframe, since, limit
            )

            if ohlcv:
                df = pd.DataFrame(
                    ohlcv,
                    columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
                )
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                return df

            return pd.DataFrame()

        except Exception as e:
            data_logger.error(f"Error fetching OHLCV for {symbol}: {e}")
            return pd.DataFrame()

    async def fetch_all_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime,
        months_per_request: int = 12
    ) -> pd.DataFrame:
        """
        Fetch complete OHLCV history for a date range.

        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe
            start_date: Start date
            end_date: End date
            months_per_request: Months per API request

        Returns:
            Complete OHLCV DataFrame
        """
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
                ohlcv = await asyncio.to_thread(
                    self.exchange.fetch_ohlcv,
                    symbol, timeframe, current_since, 1000
                )

                if not ohlcv:
                    break

                # Filter to chunk
                ohlcv = [c for c in ohlcv if c[0] <= chunk_end]
                all_ohlcv.extend(ohlcv)

                if ohlcv[-1][0] >= chunk_end:
                    break

                current_since = ohlcv[-1][0] + 1

                data_logger.debug(f"Fetched {len(ohlcv)} candles (total: {len(all_ohlcv)})")

            except Exception as e:
                data_logger.error(f"Error: {e}")
                break

        if all_ohlcv:
            df = pd.DataFrame(
                all_ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            df = df.drop_duplicates().sort_index()

            data_logger.info(f"Complete data: {len(df)} candles")
            return df

        return pd.DataFrame()

    # =========================================================================
    # TICKER & ORDERBOOK
    # =========================================================================

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        """Fetch current ticker for a symbol"""
        try:
            return await asyncio.to_thread(
                self.exchange.fetch_ticker,
                symbol
            )
        except Exception as e:
            data_logger.error(f"Error fetching ticker: {e}")
            return {}

    async def fetch_orderbook(
        self,
        symbol: str,
        limit: int = 100
    ) -> Dict[str, Any]:
        """Fetch order book"""
        try:
            return await asyncio.to_thread(
                self.exchange.fetch_order_book,
                symbol, limit
            )
        except Exception as e:
            data_logger.error(f"Error fetching orderbook: {e}")
            return {'bids': [], 'asks': []}

    async def fetch_trades(
        self,
        symbol: str,
        limit: int = 100
    ) -> List[Dict]:
        """Fetch recent trades"""
        try:
            return await asyncio.to_thread(
                self.exchange.fetch_trades,
                symbol, limit=limit
            )
        except Exception as e:
            data_logger.error(f"Error fetching trades: {e}")
            return []

    # =========================================================================
    # BINANCE SPECIFIC
    # =========================================================================

    async def binance_fetch_klines(
        self,
        symbol: str,
        interval: str,
        startTime: Optional[int] = None,
        endTime: Optional[int] = None,
        limit: int = 1000
    ) -> List[List[Any]]:
        """Fetch klines directly from Binance API"""
        params = {
            'symbol': symbol.upper(),
            'interval': interval,
            'limit': limit
        }
        if startTime:
            params['startTime'] = startTime
        if endTime:
            params['endTime'] = endTime

        data = await self._request('/api/v3/klines', params=params)
        return data

    async def binance_fetch_agg_trades(
        self,
        symbol: str,
        fromId: Optional[int] = None,
        startTime: Optional[int] = None,
        endTime: Optional[int] = None,
        limit: int = 1000
    ) -> List[Dict]:
        """Fetch aggregated trades from Binance"""
        params = {
            'symbol': symbol.upper(),
            'limit': limit
        }
        if fromId:
            params['fromId'] = fromId
        if startTime:
            params['startTime'] = startTime
        if endTime:
            params['endTime'] = endTime

        data = await self._request('/api/v3/aggTrades', params=params)
        return data

    async def binance_fetch_daily_stats(self, symbol: str) -> Dict[str, Any]:
        """Fetch 24hr price change statistics"""
        return await self._request(
            '/api/v3/ticker/24hr',
            params={'symbol': symbol.upper()}
        )

    async def binance_fetch_exchange_info(self) -> Dict[str, Any]:
        """Fetch exchange trading rules and symbol information"""
        return await self._request('/api/v3/exchangeInfo')

    # =========================================================================
    # MARKET DATA AGGREGATION
    # =========================================================================

    async def get_multi_ticker(self, symbols: List[str]) -> Dict[str, Dict]:
        """Fetch tickers for multiple symbols concurrently"""
        results = {}

        async def fetch_one(symbol: str) -> Tuple[str, Dict]:
            ticker = await self.fetch_ticker(symbol)
            return symbol, ticker

        fetched = await asyncio.gather(*[fetch_one(s) for s in symbols])
        results = dict(fetched)

        return results

    async def get_multi_orderbook(
        self,
        symbols: List[str],
        limit: int = 100
    ) -> Dict[str, Dict]:
        """Fetch order books for multiple symbols concurrently"""
        results = {}

        async def fetch_one(symbol: str) -> Tuple[str, Dict]:
            ob = await self.fetch_orderbook(symbol, limit)
            return symbol, ob

        fetched = await asyncio.gather(*[fetch_one(s) for s in symbols])
        results = dict(fetched)

        return results

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def get_timeframe_delta(self, timeframe: str) -> timedelta:
        """Get timedelta for a timeframe"""
        mapping = {
            '1m': timedelta(minutes=1),
            '5m': timedelta(minutes=5),
            '15m': timedelta(minutes=15),
            '30m': timedelta(minutes=30),
            '1h': timedelta(hours=1),
            '4h': timedelta(hours=4),
            '1d': timedelta(days=1),
            '1w': timedelta(weeks=1),
            '1M': timedelta(days=30)
        }
        return mapping.get(timeframe, timedelta(hours=1))

    def timeframe_to_ms(self, timeframe: str) -> int:
        """Convert timeframe to milliseconds"""
        mapping = {
            '1m': 60 * 1000,
            '5m': 5 * 60 * 1000,
            '15m': 15 * 60 * 1000,
            '30m': 30 * 60 * 1000,
            '1h': 60 * 60 * 1000,
            '4h': 4 * 60 * 60 * 1000,
            '1d': 24 * 60 * 60 * 1000,
            '1w': 7 * 24 * 60 * 60 * 1000,
            '1M': 30 * 24 * 60 * 60 * 1000
        }
        return mapping.get(timeframe, 60 * 60 * 1000)


class MultiExchangeFetcher:
    """
    Fetch data from multiple exchanges simultaneously.
    Useful for arbitrage research and cross-exchange analysis.
    """

    def __init__(self):
        self.fetchers: Dict[str, RESTFetcher] = {}

    def add_exchange(self, exchange_id: str) -> RESTFetcher:
        """Add an exchange fetcher"""
        if exchange_id not in self.fetchers:
            self.fetchers[exchange_id] = RESTFetcher(exchange_id)
        return self.fetchers[exchange_id]

    async def fetch_all_tickers(
        self,
        symbols: Dict[str, List[str]]
    ) -> Dict[str, Dict[str, Dict]]:
        """
        Fetch tickers from all exchanges.

        Args:
            symbols: Dict mapping exchange_id to list of symbols

        Returns:
            Dict mapping exchange_id to symbol to ticker data
        """
        results = {}

        for exchange_id, symbol_list in symbols.items():
            if exchange_id in self.fetchers:
                results[exchange_id] = await self.fetchers[exchange_id].get_multi_ticker(
                    symbol_list
                )

        return results

    async def compare_price(
        self,
        exchange_id1: str,
        exchange_id2: str,
        symbol: str
    ) -> Optional[Dict]:
        """
        Compare price of a symbol across two exchanges.

        Returns:
            Dict with price comparison
        """
        ticker1 = await self.fetchers[exchange_id1].fetch_ticker(symbol)
        ticker2 = await self.fetchers[exchange_id2].fetch_ticker(symbol)

        if ticker1 and ticker2:
            price1 = float(ticker1.get('last', 0))
            price2 = float(ticker2.get('last', 0))

            return {
                'symbol': symbol,
                'exchange1': exchange_id1,
                'exchange2': exchange_id2,
                'price1': price1,
                'price2': price2,
                'spread': price1 - price2,
                'spread_pct': ((price1 - price2) / price2) * 100 if price2 else 0
            }

        return None

    async def find_arbitrage_opportunities(
        self,
        symbol: str,
        min_spread_pct: float = 0.5
    ) -> List[Dict]:
        """
        Find arbitrage opportunities for a symbol across all exchanges.

        Args:
            symbol: Trading pair symbol
            min_spread_pct: Minimum spread percentage to report

        Returns:
            List of arbitrage opportunities
        """
        opportunities = []

        for exc1 in self.fetchers:
            for exc2 in self.fetchers:
                if exc1 != exc2:
                    comp = await self.compare_price(exc1, exc2, symbol)
                    if comp and abs(comp['spread_pct']) >= min_spread_pct:
                        opportunities.append(comp)

        return opportunities


# Factory function
def get_fetcher(exchange_id: str = "binance") -> RESTFetcher:
    """Get REST fetcher for an exchange"""
    return RESTFetcher(exchange_id)


def get_multi_fetcher() -> MultiExchangeFetcher:
    """Get multi-exchange fetcher"""
    return MultiExchangeFetcher()
