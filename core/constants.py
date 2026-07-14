"""
Constants and enumerations for the trading research platform
"""

from enum import Enum
from typing import Dict, List, Final


# =============================================================================
# TRADING CONSTANTS
# =============================================================================

class OrderType(Enum):
    """Order types"""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TAKE_PROFIT = "take_profit"
    TRAILING_STOP = "trailing_stop"


class OrderSide(Enum):
    """Order sides"""
    BUY = "buy"
    SELL = "sell"


class PositionSide(Enum):
    """Position sides"""
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class OrderStatus(Enum):
    """Order statuses"""
    PENDING = "pending"
    OPEN = "open"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(Enum):
    """Time in force options"""
    GTC = "GTC"  # Good Till Cancel
    IOC = "IOC"  # Immediate or Cancel
    FOK = "FOK"  # Fill or Kill


# =============================================================================
# INDICATOR CONSTANTS
# =============================================================================

class IndicatorType(Enum):
    """Technical indicator types"""
    # Trend indicators
    SMA = "sma"
    EMA = "ema"
    WMA = "wma"
    DEMA = "dema"
    TEMA = "tema"
    TRIMA = "trima"
    KAMA = "kama"

    # Momentum indicators
    RSI = "rsi"
    MACD = "macd"
    STOCHASTIC = "stochastic"
    CCI = "cci"
    ROC = "roc"
    MOMENTUM = "momentum"
    WILLIAMS_R = "williams_r"

    # Volatility indicators
    BOLLINGER_BANDS = "bollinger_bands"
    ATR = "atr"
    KELTNER = "keltner"
    DONCHIAN = "donchian"
    StandardDev = "std"

    # Volume indicators
    OBV = "obv"
    VWAP = "vwap"
    ADI = "adi"
    MFI = "mfi"
    CMF = "cmf"
    VWMA = "vwma"

    # Other indicators
    ICHIMOKU = "ichimoku"
    PARABOLIC_SAR = "parabolic_sar"
    ADX = "adx"


# =============================================================================
# STRATEGY CONSTANTS
# =============================================================================

class StrategyType(Enum):
    """Strategy types"""
    # Technical strategies
    MA_CROSSOVER = "ma_crossover"
    RSI_REVERSAL = "rsi_reversal"
    MACD_DIVERGENCE = "macd_divergence"
    BB_BOUNCE = "bb_bounce"
    BREAKOUT = "breakout"

    # Advanced strategies
    GRID = "grid"
    DCA = "dca"
    SCALPING = "scalping"
    SWING = "swing"
    MOMENTUM = "momentum"

    # ML strategies
    ML_PREDICTION = "ml_prediction"
    SENTIMENT = "sentiment"
    ENSEMBLE = "ensemble"

    # RL strategies
    RL_AGENT = "rl_agent"


class StrategySignal(Enum):
    """Strategy signals"""
    STRONG_BUY = 2
    BUY = 1
    NEUTRAL = 0
    SELL = -1
    STRONG_SELL = -2


# =============================================================================
# MARKET DATA CONSTANTS
# =============================================================================

SUPPORTED_SYMBOLS: Final[Dict[str, List[str]]] = {
    "binance": [
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "DOGEUSDT",
        "XRPUSDT", "DOTUSDT", "UNIUSDT", "LTCUSDT", "LINKUSDT",
        "MATICUSDT", "SOLUSDT", "AVAXUSDT", "ATOMUSDT", "FILUSDT",
        "THETAUSDT", "VETUSDT", "ETCUSDT", "XLMUSDT", "EOSUSDT"
    ],
    "coinbase": [
        "BTC-USD", "ETH-USD", "ADA-USD", "DOGE-USD",
        "XRP-USD", "DOT-USD", "UNI-USD", "LTC-USD"
    ]
}

SUPPORTED_TIMEFRAMES: Final[List[str]] = [
    "1m", "5m", "15m", "30m",
    "1h", "4h", "1d", "3d", "1w", "1M"
]

# Data limits for various APIs
API_LIMITS: Final[Dict[str, Dict[str, int]]] = {
    "binance": {
        "klines": 1000,  # Max per request
        "aggTrades": 1000,
        "trades": 1000,
        "orderBook": 5000
    },
    "coinbase": {
        "candles": 300  # Max per request
    }
}


# =============================================================================
# PERFORMANCE METRICS CONSTANTS
# =============================================================================

METRIC_DISPLAY_NAMES: Final[Dict[str, str]] = {
    "total_return": "Total Return",
    "annualized_return": "Annualized Return",
    "sharpe_ratio": "Sharpe Ratio",
    "sortino_ratio": "Sortino Ratio",
    "calmar_ratio": "Calmar Ratio",
    "max_drawdown": "Max Drawdown",
    "max_drawdown_duration": "Max Drawdown Duration",
    "volatility": "Volatility",
    "win_rate": "Win Rate",
    "profit_factor": "Profit Factor",
    "avg_win": "Average Win",
    "avg_loss": "Average Loss",
    "expectancy": "Expectancy",
    "total_trades": "Total Trades",
    "avg_trade_return": "Avg Trade Return",
    "avg_holding_time": "Avg Holding Time",
    "var_95": "VaR (95%)",
    "cvar_95": "CVaR (95%)"
}

BENCHMARKS: Final[Dict[str, str]] = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC"
}


# =============================================================================
# ML MODEL CONSTANTS
# =============================================================================

MODEL_TYPES: Final[List[str]] = [
    "lstm",
    "gru",
    "transformer",
    "xgboost",
    "lightgbm",
    "catboost",
    "prophet",
    "arima",
    "ensemble"
]

FEATURE_GROUPS: Final[Dict[str, List[str]]] = {
    "price": [
        "open", "high", "low", "close", "volume",
        "price_change", "price_change_pct", "log_return"
    ],
    "technical": [
        "sma_20", "sma_50", "sma_200", "ema_12", "ema_26",
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_middle", "bb_lower", "bb_width",
        "atr_14", "stoch_k", "stoch_d"
    ],
    "volume": [
        "volume_sma", "volume_ratio", "obv", "vwap",
        "mfi_14", "cmf", "adi"
    ],
    "onchain": [
        "active_addresses", "tx_count", "exchange_flow",
        " Whale_tx_count", "Whale_tx_volume"
    ],
    "sentiment": [
        "fear_greed_index", "social_volume",
        "news_sentiment", "twitter_sentiment"
    ]
}

DEFAULT_FEATURES: Final[List[str]] = [
    # Price features
    "close", "volume", "high", "low", "open",
    # Technical features
    "sma_20", "sma_50", "rsi_14", "macd", "macd_signal",
    "bb_upper", "bb_lower", "atr_14",
    # Returns
    "returns", "log_returns",
    # Volume
    "volume_ratio"
]


# =============================================================================
# RISK MANAGEMENT CONSTANTS
# =============================================================================

RISK_LEVELS: Final[Dict[str, float]] = {
    "conservative": 0.01,  # 1% risk per trade
    "moderate": 0.02,      # 2% risk per trade
    "aggressive": 0.05,    # 5% risk per trade
    "extreme": 0.10       # 10% risk per trade
}

MAX_POSITION_LIMITS: Final[Dict[str, float]] = {
    "single_trade": 0.20,   # Max 20% per trade
    "same_direction": 0.50,  # Max 50% in same direction
    "total_long": 1.00,     # Max 100% long
    "total_short": 0.50     # Max 50% short
}


# =============================================================================
# COLORS AND STYLING
# =============================================================================

TRADING_COLORS: Final[Dict[str, str]] = {
    "profit": "#26a69a",      # Green/teal
    "loss": "#ef5350",         # Red
    "neutral": "#90a4ae",     # Gray
    "warning": "#ffca28",      # Yellow
    "info": "#42a5f5",         # Blue
    "primary": "#7c4dff",      # Purple
    "secondary": "#ec407a"     # Pink
}

CHART_COLORS: Final[Dict[str, str]] = {
    "candle_up": "#26a69a",
    "candle_down": "#ef5350",
    "volume_up": "rgba(38, 166, 154, 0.5)",
    "volume_down": "rgba(239, 83, 80, 0.5)",
    "ma_short": "#2196F3",
    "ma_long": "#FF9800",
    "bb_upper": "#9E9E9E",
    "bb_lower": "#9E9E9E",
    "macd": "#2196F3",
    "macd_signal": "#FF9800",
    "macd_hist_pos": "#26a69a",
    "macd_hist_neg": "#ef5350"
}


# =============================================================================
# EXPORT ALL
# =============================================================================

__all__ = [
    # Trading enums
    "OrderType", "OrderSide", "PositionSide", "OrderStatus", "TimeInForce",
    # Indicator enums
    "IndicatorType",
    # Strategy enums
    "StrategyType", "StrategySignal",
    # Constants
    "SUPPORTED_SYMBOLS", "SUPPORTED_TIMEFRAMES", "API_LIMITS",
    "METRIC_DISPLAY_NAMES", "BENCHMARKS", "MODEL_TYPES",
    "FEATURE_GROUPS", "DEFAULT_FEATURES", "RISK_LEVELS",
    "MAX_POSITION_LIMITS", "TRADING_COLORS", "CHART_COLORS"
]
