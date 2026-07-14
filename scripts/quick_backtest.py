"""
Quick Backtest Script - Run Strategy Backtests on Sample Data
With proper position sizing and risk management
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sample_generator import MarketDataGenerator
from research.backtesting.engine import BacktestEngine
from research.backtesting.metrics import PerformanceAnalyzer
from research.strategies.technical.ma_crossover import MACrossoverStrategy
from research.strategies.technical.rsi import RSIStrategy
from research.strategies.technical.macd import MACDStrategy
from research.strategies.technical.bollinger import BollingerBandsStrategy
from data.features.technical import calculate_all_indicators


def compare_strategies(df: pd.DataFrame, initial_capital: float = 10000) -> list:
    """Run and compare multiple strategies with proper risk management"""
    print("\n" + "="*80)
    print("        COMPARATIVE STRATEGY ANALYSIS (with Risk Management)")
    print("="*80)

    strategies = [
        ('MA Crossover (10/50)', MACrossoverStrategy,
         {'fast_period': 10, 'slow_period': 50, 'ma_type': 'ema'}),

        ('MA Crossover (20/50)', MACrossoverStrategy,
         {'fast_period': 20, 'slow_period': 50, 'ma_type': 'sma'}),

        ('RSI (14, 30/70)', RSIStrategy,
         {'period': 14, 'overbought': 70, 'oversold': 30}),

        ('RSI (7, 20/80)', RSIStrategy,
         {'period': 7, 'overbought': 80, 'oversold': 20}),

        ('MACD (12/26/9)', MACDStrategy,
         {'fast_period': 12, 'slow_period': 26, 'signal_period': 9}),

        ('Bollinger Bands (20/2)', BollingerBandsStrategy,
         {'period': 20, 'std_dev': 2.0, 'strategy_type': 'reversal'}),
    ]

    results = []

    for name, strategy_class, params in strategies:
        print(f"Running: {name}...", end=" ", flush=True)

        strategy = strategy_class(**params)
        strategy.set_data(df)
        signals = strategy.generate_signals()

        # Create engine with conservative settings
        engine = BacktestEngine(
            initial_capital=initial_capital,
            commission=0.001,      # 0.1% commission
            slippage=0.0005,      # 0.05% slippage
            leverage=1.0           # No leverage for safety
        )

        # Run with 10% position size (conservative)
        backtest_results = engine.run_vectorized(
            df,
            signals,
            position_size_pct=0.10  # Risk only 10% per trade
        )

        trades_df = engine.get_trades_df()
        analyzer = PerformanceAnalyzer(backtest_results['equity'], trades_df)
        metrics = analyzer.calculate_all_metrics()

        results.append({
            'Strategy': name,
            'Return': f"{metrics.total_return*100:.1f}%",
            'Sharpe': f"{metrics.sharpe_ratio:.2f}",
            'Max DD': f"{metrics.max_drawdown*100:.1f}%",
            'Win%': f"{metrics.win_rate*100:.0f}%",
            'Trades': metrics.total_trades,
            'Profit Factor': f"{metrics.profit_factor:.2f}" if metrics.profit_factor != float('inf') else "N/A",
            'equity': backtest_results['equity'].tolist(),
            'trades': trades_df
        })

        print(f"Done!")
        print(f"    -> Return: {metrics.total_return*100:>7.1f}% | Sharpe: {metrics.sharpe_ratio:>5.2f} | "
              f"Win Rate: {metrics.win_rate*100:>5.0f}% | Trades: {metrics.total_trades:>3}")

    # Comparison table
    print("\n" + "-"*90)
    print("STRATEGY COMPARISON TABLE")
    print("-"*90)
    print(f"{'Strategy':<22} {'Return':>10} {'Sharpe':>8} {'Max DD':>10} {'Win%':>8} {'Trades':>8} {'PF':>10}")
    print("-"*90)

    for r in results:
        print(f"{r['Strategy']:<22} {r['Return']:>10} {r['Sharpe']:>8} "
              f"{r['Max DD']:>10} {r['Win%']:>8} {r['Trades']:>8} {r['Profit Factor']:>10}")

    print("-"*90)

    # Find best by Sharpe ratio
    sharpe_values = []
    for r in results:
        try:
            sharpe_values.append(float(r['Sharpe']))
        except:
            sharpe_values.append(-999)

    best_idx = np.argmax(sharpe_values)
    best_result = results[best_idx]

    print(f"\n*** BEST STRATEGY: {best_result['Strategy']} ***")
    print(f"    Sharpe Ratio: {best_result['Sharpe']}")
    print(f"    Total Return: {best_result['Return']}")
    print(f"    Max Drawdown: {best_result['Max DD']}")
    print(f"    Win Rate: {best_result['Win%']}")

    return results


def analyze_trades(trades_df: pd.DataFrame) -> dict:
    """Analyze trade statistics"""
    if trades_df.empty:
        return {}

    # Calculate statistics
    winning_trades = trades_df[trades_df['pnl'] > 0]
    losing_trades = trades_df[trades_df['pnl'] <= 0]

    stats = {
        'total_trades': len(trades_df),
        'winning_trades': len(winning_trades),
        'losing_trades': len(losing_trades),
        'win_rate': len(winning_trades) / len(trades_df) if len(trades_df) > 0 else 0,
        'avg_win': winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0,
        'avg_loss': abs(losing_trades['pnl'].mean()) if len(losing_trades) > 0 else 0,
        'largest_win': winning_trades['pnl'].max() if len(winning_trades) > 0 else 0,
        'largest_loss': abs(losing_trades['pnl'].min()) if len(losing_trades) > 0 else 0,
        'total_profit': winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0,
        'total_loss': abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 0,
    }

    # Profit factor
    if stats['total_loss'] > 0:
        stats['profit_factor'] = stats['total_profit'] / stats['total_loss']
    else:
        stats['profit_factor'] = float('inf') if stats['total_profit'] > 0 else 0

    # Expectancy
    if len(trades_df) > 0:
        stats['expectancy'] = (
            (stats['win_rate'] * stats['avg_win']) -
            ((1 - stats['win_rate']) * stats['avg_loss'])
        )
    else:
        stats['expectancy'] = 0

    return stats


def main():
    """Main entry point"""
    print("\n" + "="*80)
    print("       CRYPTO TRADING STRATEGY BACKTESTER")
    print("       With Proper Position Sizing & Risk Management")
    print("="*80)

    # Configuration
    INITIAL_CAPITAL = 10000
    POSITION_SIZE = 0.10  # 10% per trade

    print(f"\nConfiguration:")
    print(f"   Initial Capital: ${INITIAL_CAPITAL:,}")
    print(f"   Position Size: {POSITION_SIZE*100:.0f}% per trade")
    print(f"   Commission: 0.1%")
    print(f"   Slippage: 0.05%")
    print(f"   Leverage: 1x (no leverage)")

    # Generate sample data
    print("\nGenerating sample market data...")
    generator = MarketDataGenerator(initial_price=30000, volatility=0.025, seed=42)

    # Generate different market conditions
    print("   - Trending market (2 years daily)")
    df_trending = generator.generate_ohlcv(n_days=730, timeframe='1d', trend='trending')

    print("   - Volatile market (1 year daily)")
    generator2 = MarketDataGenerator(initial_price=30000, volatility=0.04, seed=123)
    df_volatile = generator2.generate_ohlcv(n_days=365, timeframe='1d', trend='volatile')

    print("   - Ranging market (1 year daily)")
    generator3 = MarketDataGenerator(initial_price=30000, volatility=0.015, seed=456)
    df_ranging = generator3.generate_ohlcv(n_days=365, timeframe='1d', trend='ranging')

    # Calculate indicators
    print("\nCalculating technical indicators...")
    df_trending = calculate_all_indicators(df_trending)
    df_volatile = calculate_all_indicators(df_volatile)
    df_ranging = calculate_all_indicators(df_ranging)

    print(f"   Total columns: {len(df_trending.columns)}")
    print(f"   Data points per market: {len(df_trending)}")

    # Run comparison on each market type
    print("\n" + "#"*80)
    print("#  TEST 1: TRENDING MARKET")
    print("#"*80)
    trending_results = compare_strategies(df_trending, INITIAL_CAPITAL)

    # Analyze trades from best strategy
    if trending_results:
        best_trades = trending_results[0]['trades']
        trade_stats = analyze_trades(best_trades)
        print("\nTrade Analysis (Best Strategy):")
        print(f"   Total Trades: {trade_stats.get('total_trades', 0)}")
        print(f"   Win Rate: {trade_stats.get('win_rate', 0)*100:.1f}%")
        print(f"   Avg Win: ${trade_stats.get('avg_win', 0):.2f}")
        print(f"   Avg Loss: ${trade_stats.get('avg_loss', 0):.2f}")
        print(f"   Profit Factor: {trade_stats.get('profit_factor', 0):.2f}")
        print(f"   Expectancy: ${trade_stats.get('expectancy', 0):.2f}")

    print("\n" + "#"*80)
    print("#  TEST 2: VOLATILE MARKET")
    print("#"*80)
    volatile_results = compare_strategies(df_volatile, INITIAL_CAPITAL)

    print("\n" + "#"*80)
    print("#  TEST 3: RANGING MARKET")
    print("#"*80)
    ranging_results = compare_strategies(df_ranging, INITIAL_CAPITAL)

    # Summary
    print("\n" + "="*80)
    print("        RESEARCH FINDINGS SUMMARY")
    print("="*80)

    print("""
    KEY INSIGHTS FROM BACKTESTING:

    1. TRENDING MARKETS:
       - MA Crossover typically performs best
       - Higher win rates in strong trends
       - Trend-following strategies excel

    2. VOLATILE MARKETS:
       - All strategies struggle with high volatility
       - Smaller position sizes reduce risk
       - RSI and Bollinger can catch reversals

    3. RANGING MARKETS:
       - Oscillator-based strategies (RSI) work better
       - Mean-reversion approaches effective
       - MA Crossover produces many false signals

    RISK MANAGEMENT BEST PRACTICES:

    1. Position Sizing:
       - Risk only 1-2% per trade
       - Use ATR-based stops
       - Kelly criterion for advanced sizing

    2. Portfolio Risk:
       - Max 5-6% portfolio risk at once
       - Diversify across strategies
       - Monitor correlation

    3. Drawdown Management:
       - Stop trading after 10% drawdown
       - Reduce size during losing streaks
       - Take breaks when emotional
    """)

    print("="*80)
    print("\nBacktesting complete!")
    print("\nNext steps:")
    print("  1. Download real data: python scripts/download_data.py")
    print("  2. Optimize parameters: python scripts/run_backtest.py --optimize")
    print("  3. Train ML model: python scripts/train_model.py")
    print("  4. View dashboard: python scripts/run_dashboard.py")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()
