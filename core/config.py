"""
Crypto Trading Research Platform
Core Configuration Module
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / "cache"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Create directories if they don't exist
for dir_path in [DATA_DIR, LOGS_DIR, MODELS_DIR, CACHE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# =============================================================================
# API KEYS (Load from environment)
# =============================================================================

@dataclass
class APIConfig:
    """API Configuration"""
    binance_api_key: str = field(default_factory=lambda: os.getenv("BINANCE_API_KEY", ""))
    binance_api_secret: str = field(default_factory=lambda: os.getenv("BINANCE_API_SECRET", ""))
    coinbase_key: str = field(default_factory=lambda: os.getenv("COINBASE_KEY", ""))
    coinbase_secret: str = field(default_factory=lambda: os.getenv("COINBASE_SECRET", ""))
    coingecko_api_key: str = field(default_factory=lambda: os.getenv("COINGECKO_API_KEY", ""))

    def has_binance_credentials(self) -> bool:
        return bool(self.binance_api_key and self.binance_api_secret)


# =============================================================================
# EXCHANGE CONFIGURATIONS
# =============================================================================

class Timeframe(Enum):
    """Trading timeframes"""
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    D3 = "3d"
    W1 = "1w"
    MN1 = "1M"

    @property
    def minutes(self) -> int:
        mapping = {
            "1m": 1, "5m": 5, "15m": 15, "30m": 30,
            "1h": 60, "4h": 240, "1d": 1440, "3d": 4320,
            "1w": 10080, "1M": 43200
        }
        return mapping[self.value]


@dataclass
class ExchangeConfig:
    """Exchange configuration"""
    name: str = "binance"
    sandbox: bool = False
    rate_limit: int = 1200  # requests per minute
    max_retries: int = 3
    retry_delay: float = 1.0
    timeout: int = 30


# =============================================================================
# DATABASE CONFIGURATION
# =============================================================================

@dataclass
class DatabaseConfig:
    """Database configuration"""
    host: str = field(default_factory=lambda: os.getenv("DB_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("DB_PORT", "5432")))
    name: str = field(default_factory=lambda: os.getenv("DB_NAME", "trading_research"))
    user: str = field(default_factory=lambda: os.getenv("DB_USER", "postgres"))
    password: str = field(default_factory=lambda: os.getenv("DB_PASSWORD", "postgres"))
    pool_size: int = 10
    max_overflow: int = 20

    @property
    def url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


# =============================================================================
# BACKTESTING CONFIGURATION
# =============================================================================

@dataclass
class BacktestConfig:
    """Backtesting configuration"""
    initial_capital: float = 10000.0
    commission: float = 0.001  # 0.1%
    slippage: float = 0.0005  # 0.05%
    leverage: float = 1.0

    # Risk management defaults
    max_position_size: float = 1.0  # Max % of capital per trade
    max_drawdown_threshold: float = 0.2  # 20%
    stop_loss_default: float = 0.02  # 2%
    take_profit_default: float = 0.04  # 4%

    # Execution settings
    allow_fractional: bool = True
    position_type: str = "long"  # long, short, both


# =============================================================================
# ML CONFIGURATION
# =============================================================================

@dataclass
class MLConfig:
    """Machine Learning configuration"""
    # Feature windows
    lookback_window: int = 60  # Candles to look back
    prediction_horizon: int = 12  # Candles to predict ahead

    # LSTM specific
    lstm_units: List[int] = field(default_factory=lambda: [128, 64, 32])
    lstm_dropout: float = 0.2
    lstm_epochs: int = 100
    lstm_batch_size: int = 64
    lstm_learning_rate: float = 0.001

    # Transformer specific
    transformer_heads: int = 8
    transformer_layers: int = 4
    transformer_dim: int = 128

    # XGBoost specific
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8

    # Training
    train_test_split: float = 0.8
    validation_split: float = 0.1
    early_stopping_rounds: int = 20


# =============================================================================
# RL CONFIGURATION
# =============================================================================

@dataclass
class RLConfig:
    """Reinforcement Learning configuration"""
    # Environment
    initial_balance: float = 10000.0
    max_position: int = 1
    transaction_fee: float = 0.001

    # DQN
    dqn_gamma: float = 0.99
    dqn_epsilon: float = 1.0
    dqn_epsilon_min: float = 0.01
    dqn_epsilon_decay: float = 0.995
    dqn_batch_size: int = 64
    dqn_memory_size: int = 100000
    dqn_learning_rate: float = 0.001
    dqn_target_update: int = 100

    # PPO
    ppo_gamma: float = 0.99
    ppo_lambda: float = 0.95
    ppo_clip_ratio: float = 0.2
    ppo_epochs: int = 10
    ppo_batch_size: int = 64
    ppo_learning_rate: float = 0.0003


# =============================================================================
# TRADING STRATEGIES CONFIGURATION
# =============================================================================

@dataclass
class StrategyConfig:
    """Strategy configuration template"""
    # Moving Average Crossover
    ma_fast: int = 10
    ma_slow: int = 50
    ma_type: str = "sma"  # sma, ema, wma

    # RSI
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0

    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Bollinger Bands
    bb_period: int = 20
    bb_std: float = 2.0

    # ATR for stops
    atr_period: int = 14
    atr_multiplier: float = 2.0

    # Volume
    volume_ma_period: int = 20
    volume_threshold: float = 1.5


# =============================================================================
# DATA SOURCES CONFIGURATION
# =============================================================================

@dataclass
class DataSourcesConfig:
    """Data sources configuration"""
    binance_ws_url: str = "wss://stream.binance.com:9443/ws"
    binance_rest_url: str = "https://api.binance.com/api/v3"

    coingecko_base_url: str = "https://api.coingecko.com/api/v3"

    fear_greed_url: str = "https://api.alternative.me/fng/"

    # Cache settings
    cache_ttl: int = 60  # seconds
    cache_max_size: int = 1000


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    format: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    rotation: str = "100 MB"
    retention: str = "30 days"
    console: bool = True
    file: bool = True
    file_path: Path = LOGS_DIR / "trading_research.log"


# =============================================================================
# DASHBOARD CONFIGURATION
# =============================================================================

@dataclass
class DashboardConfig:
    """Dashboard configuration"""
    host: str = "0.0.0.0"
    port: int = 8050
    debug: bool = False
    title: str = "Crypto Trading Research Dashboard"
    theme: str = "dark"

    # Update intervals (seconds)
    price_update_interval: int = 5
    portfolio_update_interval: int = 30
    chart_update_interval: int = 60


# =============================================================================
# GLOBAL CONFIG INSTANCE
# =============================================================================

class Config:
    """Global configuration manager"""

    def __init__(self):
        self.api = APIConfig()
        self.exchange = ExchangeConfig()
        self.database = DatabaseConfig()
        self.backtest = BacktestConfig()
        self.ml = MLConfig()
        self.rl = RLConfig()
        self.strategy = StrategyConfig()
        self.datasources = DataSourcesConfig()
        self.logging = LoggingConfig()
        self.dashboard = DashboardConfig()

    def load_yaml_config(self, config_path: Path) -> Dict[str, Any]:
        """Load additional configuration from YAML file"""
        if config_path.exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        return {}

    def save_yaml_config(self, config: Dict[str, Any], config_path: Path):
        """Save configuration to YAML file"""
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)


# Global config instance
config = Config()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_data_path(symbol: str, timeframe: str) -> Path:
    """Get data file path for symbol and timeframe"""
    return DATA_DIR / f"{symbol}_{timeframe}.parquet"


def get_model_path(model_name: str, symbol: str) -> Path:
    """Get model file path"""
    return MODELS_DIR / f"{model_name}_{symbol}.pkl"


def get_cache_path(cache_name: str) -> Path:
    """Get cache file path"""
    return CACHE_DIR / f"{cache_name}.cache"


# Export commonly used items
__all__ = [
    "config", "Timeframe", "APIConfig", "ExchangeConfig",
    "DatabaseConfig", "BacktestConfig", "MLConfig", "RLConfig",
    "StrategyConfig", "DataSourcesConfig", "LoggingConfig",
    "DashboardConfig", "PROJECT_ROOT", "DATA_DIR", "CONFIG_DIR",
    "LOGS_DIR", "MODELS_DIR", "CACHE_DIR", "get_data_path",
    "get_model_path", "get_cache_path"
]
