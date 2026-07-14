"""
SQLite Database Operations for Local Data Storage
"""

import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import pandas as pd
from loguru import logger

from core.config import DATA_DIR
from core.logger import data_logger


class Database:
    """
    SQLite database manager for local data storage.
    Supports OHLCV data, trade data, indicators, and backtest results.
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize database.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path or (DATA_DIR / "trading_research.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn: Optional[sqlite3.Connection] = None
        self._connect()
        self._init_tables()

        data_logger.info(f"Database initialized: {self.db_path}")

    def _connect(self):
        """Establish database connection"""
        self.conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None
        )
        self.conn.row_factory = sqlite3.Row

        # Enable foreign keys
        self.conn.execute("PRAGMA foreign_keys = ON")

    def _init_tables(self):
        """Initialize database tables"""
        queries = [
            # OHLCV data table
            """
            CREATE TABLE IF NOT EXISTS ohlcv (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                quote_volume REAL,
                trades_count INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(symbol, timeframe, timestamp)
            )
            """,
            # Index on ohlcv
            """
            CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_timeframe
            ON ohlcv(symbol, timeframe, timestamp)
            """,

            # Technical indicators cache
            """
            CREATE TABLE IF NOT EXISTS indicators (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                indicator_name TEXT NOT NULL,
                value REAL,
                params TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(symbol, timeframe, timestamp, indicator_name, params)
            )
            """,

            # Index on indicators
            """
            CREATE INDEX IF NOT EXISTS idx_indicators_lookup
            ON indicators(symbol, timeframe, timestamp, indicator_name)
            """,

            # Backtest results
            """
            CREATE TABLE IF NOT EXISTS backtest_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy_name TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                initial_capital REAL NOT NULL,
                final_capital REAL NOT NULL,
                total_return REAL,
                sharpe_ratio REAL,
                max_drawdown REAL,
                win_rate REAL,
                total_trades INTEGER,
                parameters TEXT,
                equity_curve TEXT,
                trades_log TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """,

            # ML Models metadata
            """
            CREATE TABLE IF NOT EXISTS ml_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                model_type TEXT NOT NULL,
                symbol TEXT,
                timeframe TEXT,
                parameters TEXT,
                metrics TEXT,
                feature_importance TEXT,
                training_date TEXT,
                model_file TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """,

            # Research experiments
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_name TEXT NOT NULL,
                description TEXT,
                hypothesis TEXT,
                methodology TEXT,
                results TEXT,
                conclusion TEXT,
                status TEXT DEFAULT 'pending',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """,

            # Trade signals log
            """
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                signal_type TEXT NOT NULL,
                signal_strength REAL,
                price REAL,
                confidence REAL,
                metadata TEXT,
                executed BOOLEAN DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """,

            # Whale transactions
            """
            CREATE TABLE IF NOT EXISTS whale_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                amount REAL NOT NULL,
                amount_usd REAL,
                wallet_address TEXT,
                exchange TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        ]

        for query in queries:
            self.conn.execute(query)

        self.conn.commit()
        data_logger.info("Database tables initialized")

    # =========================================================================
    # OHLCV OPERATIONS
    # =========================================================================

    def insert_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        data: pd.DataFrame
    ) -> int:
        """
        Insert OHLCV data into database.

        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe
            data: DataFrame with OHLCV data

        Returns:
            Number of rows inserted
        """
        records = []
        for idx, row in data.iterrows():
            records.append((
                symbol,
                timeframe,
                idx.isoformat() if isinstance(idx, pd.Timestamp) else str(idx),
                row['open'],
                row['high'],
                row['low'],
                row['close'],
                row['volume'],
                row.get('quote_volume'),
                row.get('trades_count')
            ))

        query = """
        INSERT OR REPLACE INTO ohlcv
        (symbol, timeframe, timestamp, open, high, low, close, volume, quote_volume, trades_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        self.conn.executemany(query, records)
        self.conn.commit()

        data_logger.debug(f"Inserted {len(records)} candles for {symbol} {timeframe}")
        return len(records)

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Retrieve OHLCV data from database.

        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe
            start_date: Start date (ISO format)
            end_date: End date (ISO format)
            limit: Maximum number of rows

        Returns:
            DataFrame with OHLCV data
        """
        query = """
        SELECT timestamp, open, high, low, close, volume, quote_volume, trades_count
        FROM ohlcv
        WHERE symbol = ? AND timeframe = ?
        """
        params: List[Any] = [symbol, timeframe]

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)

        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " ORDER BY timestamp ASC"

        if limit:
            query += f" LIMIT {limit}"

        df = pd.read_sql_query(query, self.conn, params=params)
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)

        return df

    def get_latest_candle(
        self,
        symbol: str,
        timeframe: str
    ) -> Optional[Dict[str, Any]]:
        """Get the most recent candle"""
        query = """
        SELECT * FROM ohlcv
        WHERE symbol = ? AND timeframe = ?
        ORDER BY timestamp DESC
        LIMIT 1
        """
        cursor = self.conn.execute(query, [symbol, timeframe])
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_ohlcv_count(self, symbol: str, timeframe: str) -> int:
        """Get total candle count for symbol/timeframe"""
        query = """
        SELECT COUNT(*) FROM ohlcv
        WHERE symbol = ? AND timeframe = ?
        """
        cursor = self.conn.execute(query, [symbol, timeframe])
        return cursor.fetchone()[0]

    # =========================================================================
    # INDICATOR OPERATIONS
    # =========================================================================

    def insert_indicators(
        self,
        symbol: str,
        timeframe: str,
        timestamp: str,
        indicators: Dict[str, float],
        params: Optional[Dict] = None
    ) -> None:
        """Insert technical indicator values"""
        params_str = str(params) if params else None

        for name, value in indicators.items():
            self.conn.execute(
                """
                INSERT OR REPLACE INTO indicators
                (symbol, timeframe, timestamp, indicator_name, value, params)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (symbol, timeframe, timestamp, name, value, params_str)
            )
        self.conn.commit()

    def get_indicators(
        self,
        symbol: str,
        timeframe: str,
        indicator_name: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Retrieve indicator data"""
        query = "SELECT * FROM indicators WHERE symbol = ? AND timeframe = ?"
        params: List[Any] = [symbol, timeframe]

        if indicator_name:
            query += " AND indicator_name = ?"
            params.append(indicator_name)

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)

        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " ORDER BY timestamp ASC"

        return pd.read_sql_query(query, self.conn, params=params)

    # =========================================================================
    # BACKTEST OPERATIONS
    # =========================================================================

    def save_backtest_result(
        self,
        result: Dict[str, Any]
    ) -> int:
        """Save backtest result"""
        import json

        query = """
        INSERT INTO backtest_results
        (strategy_name, symbol, timeframe, start_date, end_date, initial_capital,
         final_capital, total_return, sharpe_ratio, max_drawdown, win_rate,
         total_trades, parameters, equity_curve, trades_log)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        cursor = self.conn.execute(query, [
            result['strategy_name'],
            result['symbol'],
            result['timeframe'],
            result['start_date'],
            result['end_date'],
            result['initial_capital'],
            result['final_capital'],
            result.get('total_return'),
            result.get('sharpe_ratio'),
            result.get('max_drawdown'),
            result.get('win_rate'),
            result.get('total_trades'),
            json.dumps(result.get('parameters', {})),
            json.dumps(result.get('equity_curve', [])),
            json.dumps(result.get('trades_log', []))
        ])
        self.conn.commit()

        return cursor.lastrowid

    def get_backtest_results(
        self,
        strategy_name: Optional[str] = None,
        symbol: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Retrieve backtest results"""
        query = "SELECT * FROM backtest_results WHERE 1=1"
        params: List[Any] = []

        if strategy_name:
            query += " AND strategy_name = ?"
            params.append(strategy_name)

        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cursor = self.conn.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]

    # =========================================================================
    # SIGNAL OPERATIONS
    # =========================================================================

    def save_signal(
        self,
        timestamp: str,
        symbol: str,
        timeframe: str,
        strategy: str,
        signal_type: str,
        signal_strength: float,
        price: float,
        confidence: float,
        metadata: Optional[Dict] = None
    ) -> int:
        """Save a trading signal"""
        import json

        cursor = self.conn.execute(
            """
            INSERT INTO signals
            (timestamp, symbol, timeframe, strategy, signal_type,
             signal_strength, price, confidence, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp, symbol, timeframe, strategy, signal_type,
                signal_strength, price, confidence, json.dumps(metadata or {})
            )
        )
        self.conn.commit()
        return cursor.lastrowid

    def get_signals(
        self,
        symbol: Optional[str] = None,
        strategy: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 100
    ) -> pd.DataFrame:
        """Retrieve trading signals"""
        query = "SELECT * FROM signals WHERE 1=1"
        params: List[Any] = []

        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)

        if strategy:
            query += " AND strategy = ?"
            params.append(strategy)

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)

        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        df = pd.read_sql_query(query, self.conn, params=params)
        if not df.empty and 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df

    # =========================================================================
    # EXPERIMENT OPERATIONS
    # =========================================================================

    def save_experiment(
        self,
        name: str,
        description: str,
        hypothesis: str,
        methodology: str
    ) -> int:
        """Save a research experiment"""
        cursor = self.conn.execute(
            """
            INSERT INTO experiments
            (experiment_name, description, hypothesis, methodology)
            VALUES (?, ?, ?, ?)
            """,
            (name, description, hypothesis, methodology)
        )
        self.conn.commit()
        return cursor.lastrowid

    def update_experiment(
        self,
        experiment_id: int,
        results: Optional[str] = None,
        conclusion: Optional[str] = None,
        status: Optional[str] = None
    ) -> None:
        """Update experiment with results"""
        updates = []
        params: List[Any] = []

        if results:
            updates.append("results = ?")
            params.append(results)

        if conclusion:
            updates.append("conclusion = ?")
            params.append(conclusion)

        if status:
            updates.append("status = ?")
            params.append(status)

        updates.append("updated_at = CURRENT_TIMESTAMP")
        params.append(experiment_id)

        query = f"UPDATE experiments SET {', '.join(updates)} WHERE id = ?"
        self.conn.execute(query, params)
        self.conn.commit()

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def vacuum(self):
        """Optimize database"""
        self.conn.execute("VACUUM")
        data_logger.info("Database vacuumed")

    def backup(self, backup_path: Path):
        """Create database backup"""
        import shutil
        shutil.copy2(self.db_path, backup_path)
        data_logger.info(f"Database backed up to {backup_path}")

    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            data_logger.info("Database connection closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Singleton instance
_db: Optional[Database] = None


def get_database(db_path: Optional[Path] = None) -> Database:
    """Get or create database singleton"""
    global _db
    if _db is None:
        _db = Database(db_path)
    return _db
