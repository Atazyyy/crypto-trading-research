"""
Backtest Script using Real Data from Binance
Run strategy backtests on downloaded real market data
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from research.backtesting.engine import BacktestEngine
from research.backtesting.metrics import PerformanceAnalyzer
from research.strategies.technical.ma_crossover import MACrossoverStrategy
from research.strategies.technical.rsi import RSIStrategy
from research.strategies.technical.macd import MACDStrategy
from research.strategies.technical.bollinger import BollingerBandsStrategy
from data.features.technical import calculate_all_indicators


def load_real_data(symbol: str = "BTCUSDT", timeframe: str = "1d") -> pd.DataFrame:
    """Load real data from CSV"""
    data_path = Path("data") / f"{symbol}_{timeframe}.csv"

    if not data_path.exists():
        print(f"Data not found: {data_path}")
        print("Run: python scripts/download_real_data.py --symbol BTCUSDT --timeframe 1d --days 365")
        return pd.DataFrame()

    df = pd.read_csv(data_path, index_col='timestamp', parse_dates=True)
    df = df.sort_index()

    print(f"\nLoaded {len(df)} candles from {df.index[0]} to {df.index[-1]}")
    print(f"Price range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")

    return df


def analyze_market(df: pd.DataFrame) -> dict:
    """Analyze market characteristics"""
    returns = df['close'].pct_change().dropna()

    # Identify market regime
    recent_return = df['close'].pct_change(30).iloc[-1]
    volatility = returns.std()

    if recent_return > 0.05:
        regime = "STRONG UPTREND"
    elif recent_return > 0:
        regime = "UPTREND"
    elif recent_return < -0.05:
        regime = "STRONG DOWNTREND"
    elif recent_return < 0:
        regime = "DOWNTREND"
    else:
        regime = "RANGING"

    # Calculate some stats
    high_low_range = (df['high'].max() - df['low'].min()) / df['close'].mean()
    avg_range = df['high'].sub(df['low']).mean() / df['close'].mean()

    return {
        'regime': regime,
        'recent_return_30d': recent_return,
        'volatility': volatility,
        'annual_vol': volatility * np.sqrt(365),
        'high_low_range': high_low_range,
        'avg_daily_range': avg_range
    }


def run_backtest(
    df: pd.DataFrame,
    strategy_name: str,
    strategy_class,
    strategy_params: dict,
    initial_capital: float = 10000,
    position_size: float = 0.10
) -> dict:
    """Run a single backtest"""
    # Calculate indicators
    df_with_indicators = calculate_all_indicators(df.copy())

    # Initialize strategy
    strategy = strategy_class(**strategy_params)
    strategy.set_data(df_with_indicators)
    signals = strategy.generate_signals()

    # Run backtest
    engine = BacktestEngine(
        initial_capital=initial_capital,
        commission=0.001,
        slippage=0.0005
    )

    results = engine.run_vectorized(
        df_with_indicators,
        signals,
        position_size_pct=position_size
    )

    trades_df = engine.get_trades_df()
    analyzer = PerformanceAnalyzer(results['equity'], trades_df)
    metrics = analyzer.calculate_all_metrics()

    return {
        'strategy': strategy_name,
        'params': strategy_params,
        'metrics': metrics,
        'equity': results['equity'].tolist(),
        'trades': trades_df
    }


def compare_strategies_on_real_data(df: pd.DataFrame) -> pd.DataFrame:
    """Compare all strategies on real data"""
    print("\n" + "="*80)
    print("REAL DATA BACKTEST - STRATEGY COMPARISON")
    print("="*80)

    # Analyze market first
    market_info = analyze_market(df)
    print(f"\nMarket Analysis:")
    print(f"  Regime: {market_info['regime']}")
    print(f"  30-day Return: {market_info['recent_return_30d']*100:.2f}%")
    print(f"  Annual Volatility: {market_info['annual_vol']*100:.2f}%")
    print(f"  Avg Daily Range: {market_info['avg_daily_range']*100:.2f}%")

    # Define strategies to test
    strategies = [
        # MA Crossover strategies
        ("MA(10,50) EMA", MACrossoverStrategy,
         {'fast_period': 10, 'slow_period': 50, 'ma_type': 'ema'}),
        ("MA(20,50) SMA", MACrossoverStrategy,
         {'fast_period': 20, 'slow_period': 50, 'ma_type': 'sma'}),
        ("MA(20,200) EMA", MACrossoverStrategy,
         {'fast_period': 20, 'slow_period': 200, 'ma_type': 'ema'}),

        # RSI strategies
        ("RSI(14)", RSIStrategy,
         {'period': 14, 'overbought': 70, 'oversold': 30}),
        ("RSI(7)", RSIStrategy,
         {'period': 7, 'overbought': 80, 'oversold': 20}),
        ("RSI(21)", RSIStrategy,
         {'period': 21, 'overbought': 65, 'oversold': 35}),

        # MACD strategies
        ("MACD(12,26,9)", MACDStrategy,
         {'fast_period': 12, 'slow_period': 26, 'signal_period': 9}),
        ("MACD(8,17,9)", MACDStrategy,
         {'fast_period': 8, 'slow_period': 17, 'signal_period': 9}),

        # Bollinger strategies
        ("BB(20,2)", BollingerBandsStrategy,
         {'period': 20, 'std_dev': 2.0, 'strategy_type': 'reversal'}),
        ("BB(20,2.5)", BollingerBandsStrategy,
         {'period': 20, 'std_dev': 2.5, 'strategy_type': 'reversal'}),
    ]

    results = []

    print(f"\nRunning {len(strategies)} strategies...\n")

    for name, strategy_class, params in strategies:
        print(f"  Testing {name}...", end=" ", flush=True)

        try:
            result = run_backtest(df, name, strategy_class, params)
            metrics = result['metrics']

            print(f"Done!")
            print(f"    Return: {metrics.total_return*100:>7.2f}% | "
                  f"Sharpe: {metrics.sharpe_ratio:>5.2f} | "
                  f"MaxDD: {metrics.max_drawdown*100:>7.2f}% | "
                  f"Win%: {metrics.win_rate*100:>5.1f}% | "
                  f"Trades: {metrics.total_trades:>3}")

            results.append({
                'Strategy': name,
                'Return': f"{metrics.total_return*100:.1f}%",
                'Sharpe': f"{metrics.sharpe_ratio:.2f}",
                'MaxDD': f"{metrics.max_drawdown*100:.1f}%",
                'Win%': f"{metrics.win_rate*100:.0f}%",
                'Trades': metrics.total_trades,
                'Profit Factor': f"{metrics.profit_factor:.2f}" if metrics.profit_factor != float('inf') else "N/A",
                'sortino': metrics.sortino_ratio,
                'result': result
            })

        except Exception as e:
            print(f"Error: {e}")
            results.append({
                'Strategy': name,
                'Return': 'ERROR',
                'Sharpe': 'ERROR',
                'MaxDD': 'ERROR',
                'Win%': 'ERROR',
                'Trades': 0,
                'Profit Factor': 'ERROR',
                'sortino': 0,
                'result': None
            })

    # Sort by Sharpe ratio
    results.sort(key=lambda x: x['sortino'], reverse=True)

    # Print summary table
    print("\n" + "-"*100)
    print("STRATEGY RANKING (sorted by Sortino Ratio)")
    print("-"*100)
    print(f"{'Rank':<5} {'Strategy':<18} {'Return':>10} {'Sharpe':>8} {'Sortino':>8} {'MaxDD':>10} {'Win%':>8} {'Trades':>8}")
    print("-"*100)

    for i, r in enumerate(results, 1):
        print(f"{i:<5} {r['Strategy']:<18} {r['Return']:>10} {r['Sharpe']:>8} "
              f"{r['sortino']:>8.2f} {r['MaxDD']:>10} {r['Win%']:>8} {r['Trades']:>8}")

    print("-"*100)

    # Best strategy
    best = results[0]
    print(f"\n*** BEST STRATEGY: {best['Strategy']} ***")
    print(f"    Return: {best['Return']} | Sharpe: {best['Sharpe']} | Sortino: {best['sortino']:.2f}")

    return pd.DataFrame(results)


def main():
    """Main entry point"""
    print("\n" + "="*80)
    print("CRYPTO TRADING BACKTEST - REAL DATA")
    print("="*80)

    # Load data
    df = load_real_data("BTCUSDT", "1d")

    if df.empty:
        return

    # Compare strategies
    results = compare_strategies_on_real_data(df)

    # Save results
    output_path = Path("data/backtest_results.csv")
    results_df = results[['Strategy', 'Return', 'Sharpe', 'MaxDD', 'Win%', 'Trades', 'Profit Factor']]
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    print("\n" + "="*80)


if __name__ == '__main__':
    main()
