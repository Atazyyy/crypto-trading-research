"""
Backtest Runner Script
Run backtests with various strategies and parameters
"""

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from research.backtesting.engine import BacktestEngine, PerformanceAnalyzer
from research.strategies.base import BaseStrategy, SignalType
from research.strategies.technical.ma_crossover import MACrossoverStrategy
from research.strategies.technical.rsi import RSIStrategy
from research.strategies.technical.macd import MACDStrategy
from research.strategies.technical.bollinger import BollingerBandsStrategy
from data.storage.database import Database
from data.features.technical import TechnicalIndicators


# Strategy registry
STRATEGIES = {
    'ma_crossover': MACrossoverStrategy,
    'rsi': RSIStrategy,
    'macd': MACDStrategy,
    'bollinger': BollingerBandsStrategy,
}


def load_data(symbol: str, timeframe: str, db: Database = None) -> pd.DataFrame:
    """Load data from database"""
    if db is None:
        db = Database()

    df = db.get_ohlcv(symbol, timeframe)

    if df.empty:
        logger.warning(f"No data found in database for {symbol} {timeframe}")
        return df

    logger.info(f"Loaded {len(df)} candles from database")

    return df


def run_single_backtest(
    df: pd.DataFrame,
    strategy_name: str,
    strategy_params: dict,
    initial_capital: float = 10000,
    commission: float = 0.001,
    slippage: float = 0.0005
) -> dict:
    """
    Run a single backtest.

    Args:
        df: OHLCV data
        strategy_name: Name of strategy
        strategy_params: Strategy parameters
        initial_capital: Starting capital
        commission: Commission rate
        slippage: Slippage rate

    Returns:
        Dict with backtest results
    """
    logger.info(f"Running {strategy_name} with params: {strategy_params}")

    # Get strategy class
    strategy_class = STRATEGIES.get(strategy_name)
    if strategy_class is None:
        logger.error(f"Unknown strategy: {strategy_name}")
        return {}

    # Create strategy
    strategy = strategy_class(**strategy_params)

    # Set data and generate signals
    strategy.set_data(df)
    signals = strategy.generate_signals()

    # Run backtest
    engine = BacktestEngine(
        initial_capital=initial_capital,
        commission=commission,
        slippage=slippage
    )

    results = engine.run_vectorized(df, signals)

    # Calculate performance metrics
    analyzer = PerformanceAnalyzer(results['equity'])
    metrics = analyzer.calculate_all_metrics()

    # Get trades
    trades_df = engine.get_trades_df()

    # Compile results
    backtest_results = {
        'strategy': strategy_name,
        'parameters': strategy_params,
        'data_info': {
            'symbol': 'unknown',
            'timeframe': 'unknown',
            'start_date': str(df.index[0]),
            'end_date': str(df.index[-1]),
            'candles': len(df)
        },
        'config': {
            'initial_capital': initial_capital,
            'commission': commission,
            'slippage': slippage
        },
        'metrics': {
            'total_return': metrics.total_return,
            'annualized_return': metrics.annualized_return,
            'volatility': metrics.volatility,
            'sharpe_ratio': metrics.sharpe_ratio,
            'sortino_ratio': metrics.sortino_ratio,
            'calmar_ratio': metrics.calmar_ratio,
            'max_drawdown': metrics.max_drawdown,
            'win_rate': metrics.win_rate,
            'profit_factor': metrics.profit_factor,
            'expectancy': metrics.expectancy,
            'total_trades': metrics.total_trades if hasattr(metrics, 'total_trades') else len(trades_df)
        },
        'equity_curve': results['equity'].tolist(),
        'trades': trades_df.to_dict('records') if not trades_df.empty else []
    }

    logger.info(f"Backtest complete: Return={metrics.total_return*100:.2f}%, "
                f"Sharpe={metrics.sharpe_ratio:.2f}, "
                f"Win Rate={metrics.win_rate*100:.1f}%")

    return backtest_results


def run_parameter_optimization(
    df: pd.DataFrame,
    strategy_name: str,
    param_grid: dict,
    initial_capital: float = 10000
) -> pd.DataFrame:
    """
    Run parameter optimization.

    Args:
        df: OHLCV data
        strategy_name: Strategy name
        param_grid: Parameter grid
        initial_capital: Starting capital

    Returns:
        DataFrame with optimization results
    """
    from itertools import product

    logger.info(f"Running parameter optimization for {strategy_name}")
    logger.info(f"Parameter grid: {param_grid}")

    # Generate parameter combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(product(*values))

    logger.info(f"Testing {len(combinations)} parameter combinations")

    results = []

    for i, combo in enumerate(combinations):
        params = dict(zip(keys, combo))

        try:
            backtest_results = run_single_backtest(
                df=df,
                strategy_name=strategy_name,
                strategy_params=params,
                initial_capital=initial_capital
            )

            results.append({
                'params': params,
                'total_return': backtest_results['metrics']['total_return'],
                'sharpe_ratio': backtest_results['metrics']['sharpe_ratio'],
                'max_drawdown': backtest_results['metrics']['max_drawdown'],
                'win_rate': backtest_results['metrics']['win_rate'],
                'profit_factor': backtest_results['metrics']['profit_factor'],
                'total_trades': backtest_results['metrics']['total_trades']
            })

            logger.info(f"[{i+1}/{len(combinations)}] {params} -> "
                       f"Sharpe: {backtest_results['metrics']['sharpe_ratio']:.2f}")

        except Exception as e:
            logger.error(f"Error with params {params}: {e}")

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        # Find best parameters
        best_idx = results_df['sharpe_ratio'].idxmax()
        best_params = results_df.loc[best_idx, 'params']

        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best Sharpe Ratio: {results_df.loc[best_idx, 'sharpe_ratio']:.2f}")

    return results_df


def compare_strategies(
    df: pd.DataFrame,
    strategies: list,
    initial_capital: float = 10000
) -> pd.DataFrame:
    """
    Compare multiple strategies.

    Args:
        df: OHLCV data
        strategies: List of strategy configurations
        initial_capital: Starting capital

    Returns:
        DataFrame with comparison results
    """
    logger.info(f"Comparing {len(strategies)} strategies")

    results = []

    for strategy_config in strategies:
        strategy_name = strategy_config['name']
        strategy_params = strategy_config.get('params', {})

        try:
            backtest_results = run_single_backtest(
                df=df,
                strategy_name=strategy_name,
                strategy_params=strategy_params,
                initial_capital=initial_capital
            )

            results.append({
                'strategy': strategy_name,
                'params': str(strategy_params),
                'total_return': backtest_results['metrics']['total_return'],
                'sharpe_ratio': backtest_results['metrics']['sharpe_ratio'],
                'max_drawdown': backtest_results['metrics']['max_drawdown'],
                'win_rate': backtest_results['metrics']['win_rate'],
                'profit_factor': backtest_results['metrics']['profit_factor'],
                'total_trades': backtest_results['metrics']['total_trades']
            })

        except Exception as e:
            logger.error(f"Error with {strategy_name}: {e}")

    comparison_df = pd.DataFrame(results)

    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values('sharpe_ratio', ascending=False)

        logger.info("\n" + "="*80)
        logger.info("STRATEGY COMPARISON RESULTS")
        logger.info("="*80)
        logger.info(comparison_df.to_string(index=False))
        logger.info("="*80)

    return comparison_df


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Run trading strategy backtests')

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
        '--strategy', '-S',
        type=str,
        choices=list(STRATEGIES.keys()) + ['all', 'compare'],
        default='ma_crossover',
        help='Strategy to backtest'
    )

    parser.add_argument(
        '--params',
        type=str,
        help='Strategy parameters as JSON string'
    )

    parser.add_argument(
        '--optimize',
        action='store_true',
        help='Run parameter optimization'
    )

    parser.add_argument(
        '--capital', '-c',
        type=float,
        default=10000,
        help='Initial capital (default: 10000)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output file for results (JSON)'
    )

    args = parser.parse_args()

    # Load data
    db = Database()
    df = load_data(args.symbol, args.timeframe, db)

    if df.empty:
        logger.error("No data available. Run download_data.py first.")
        return

    # Parse parameters
    strategy_params = {}
    if args.params:
        strategy_params = json.loads(args.params)

    # Run backtest
    if args.strategy == 'compare' or args.strategy == 'all':
        # Compare multiple strategies
        strategies = [
            {'name': 'ma_crossover', 'params': {'fast_period': 10, 'slow_period': 50}},
            {'name': 'rsi', 'params': {'period': 14, 'overbought': 70, 'oversold': 30}},
            {'name': 'macd', 'params': {'fast_period': 12, 'slow_period': 26, 'signal_period': 9}},
            {'name': 'bollinger', 'params': {'period': 20, 'std_dev': 2.0}}
        ]

        results_df = compare_strategies(df, strategies, args.capital)

        if args.output:
            results_df.to_csv(args.output, index=False)
            logger.info(f"Results saved to {args.output}")

    elif args.optimize:
        # Parameter optimization
        param_grids = {
            'ma_crossover': {
                'fast_period': [5, 10, 15, 20],
                'slow_period': [30, 50, 100],
                'ma_type': ['sma', 'ema']
            },
            'rsi': {
                'period': [7, 14, 21],
                'overbought': [65, 70, 75],
                'oversold': [25, 30, 35]
            },
            'macd': {
                'fast_period': [8, 12, 16],
                'slow_period': [20, 26],
                'signal_period': [7, 9]
            },
            'bollinger': {
                'period': [15, 20, 30],
                'std_dev': [1.5, 2.0, 2.5]
            }
        }

        param_grid = param_grids.get(args.strategy, {})
        results_df = run_parameter_optimization(df, args.strategy, param_grid, args.capital)

        if args.output:
            results_df.to_csv(args.output, index=False)
            logger.info(f"Results saved to {args.output}")

    else:
        # Single backtest
        results = run_single_backtest(
            df=df,
            strategy_name=args.strategy,
            strategy_params=strategy_params,
            initial_capital=args.capital
        )

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            logger.info(f"Results saved to {args.output}")

        # Print summary
        logger.info("\n" + "="*60)
        logger.info("BACKTEST RESULTS SUMMARY")
        logger.info("="*60)
        logger.info(f"Strategy: {results['strategy']}")
        logger.info(f"Parameters: {results['parameters']}")
        logger.info(f"Total Return: {results['metrics']['total_return']*100:.2f}%")
        logger.info(f"Sharpe Ratio: {results['metrics']['sharpe_ratio']:.2f}")
        logger.info(f"Max Drawdown: {results['metrics']['max_drawdown']*100:.2f}%")
        logger.info(f"Win Rate: {results['metrics']['win_rate']*100:.1f}%")
        logger.info(f"Total Trades: {results['metrics']['total_trades']}")
        logger.info("="*60)


if __name__ == '__main__':
    main()
