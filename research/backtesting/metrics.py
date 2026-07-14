"""
Performance Metrics and Analytics
Comprehensive risk and return analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy import stats
from loguru import logger


@dataclass
class PerformanceMetrics:
    """Container for performance metrics"""
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    win_rate: float
    profit_factor: float
    expectancy: float
    avg_trade_return: float
    var_95: float
    cvar_95: float
    total_trades: int = 0


class PerformanceAnalyzer:
    """
    Comprehensive performance analysis for trading strategies.
    """

    def __init__(self, equity_curve, trades: Optional[pd.DataFrame] = None):
        """
        Initialize analyzer.

        Args:
            equity_curve: Series or list of equity values
            trades: Optional DataFrame of trade records
        """
        if isinstance(equity_curve, list):
            self.equity = pd.Series(equity_curve)
        else:
            self.equity = equity_curve
        self.trades = trades
        self.returns = self.equity.pct_change().dropna()

    def calculate_all_metrics(
        self,
        risk_free_rate: float = 0.0,
        trading_days: int = 252
    ) -> PerformanceMetrics:
        """
        Calculate all performance metrics.

        Args:
            risk_free_rate: Annual risk-free rate
            trading_days: Number of trading days per year

        Returns:
            PerformanceMetrics object
        """
        metrics = PerformanceMetrics(
            total_return=self.total_return(),
            annualized_return=self.annualized_return(trading_days),
            volatility=self.volatility(trading_days),
            sharpe_ratio=self.sharpe_ratio(risk_free_rate, trading_days),
            sortino_ratio=self.sortino_ratio(risk_free_rate, trading_days),
            calmar_ratio=self.calmar_ratio(),
            max_drawdown=self.max_drawdown(),
            max_drawdown_duration=self.max_drawdown_duration(trading_days),
            win_rate=self.win_rate(),
            profit_factor=self.profit_factor(),
            expectancy=self.expectancy(),
            avg_trade_return=self.avg_trade_return(),
            var_95=self.value_at_risk(0.95),
            cvar_95=self.conditional_var(0.95),
            total_trades=len(self.trades) if self.trades is not None else 0
        )

        return metrics

    def total_return(self) -> float:
        """Calculate total return"""
        if len(self.equity) < 2:
            return 0.0
        return (self.equity.iloc[-1] / self.equity.iloc[0]) - 1

    def annualized_return(self, periods_per_year: int = 252) -> float:
        """Calculate annualized return"""
        total_ret = self.total_return()
        n_periods = len(self.equity)

        if n_periods < 2 or total_ret <= -1:
            return 0.0

        return (1 + total_ret) ** (periods_per_year / n_periods) - 1

    def volatility(self, periods_per_year: int = 252) -> float:
        """Calculate annualized volatility"""
        if len(self.returns) < 2:
            return 0.0
        return self.returns.std() * np.sqrt(periods_per_year)

    def sharpe_ratio(
        self,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Sharpe Ratio.

        Sharpe = (Return - RiskFree) / Volatility
        """
        vol = self.volatility(periods_per_year)

        if vol == 0:
            return 0.0

        ann_return = self.annualized_return(periods_per_year)
        excess_return = ann_return - risk_free_rate

        return excess_return / vol

    def sortino_ratio(
        self,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Sortino Ratio.

        Sortino = (Return - RiskFree) / Downside Deviation
        """
        downside_returns = self.returns[self.returns < 0]

        if len(downside_returns) < 2:
            return 0.0

        downside_std = downside_returns.std() * np.sqrt(periods_per_year)

        if downside_std == 0:
            return 0.0

        ann_return = self.annualized_return(periods_per_year)
        excess_return = ann_return - risk_free_rate

        return excess_return / downside_std

    def calmar_ratio(self) -> float:
        """Calculate Calmar Ratio (Annualized Return / Max Drawdown)"""
        max_dd = abs(self.max_drawdown())

        if max_dd == 0:
            return 0.0

        return self.annualized_return() / max_dd

    def max_drawdown(self) -> float:
        """Calculate maximum drawdown"""
        if len(self.equity) < 2:
            return 0.0

        cummax = self.equity.cummax()
        drawdown = (self.equity - cummax) / cummax

        return drawdown.min()

    def max_drawdown_duration(self, periods_per_year: int = 252) -> int:
        """Calculate maximum drawdown duration in periods"""
        if len(self.equity) < 2:
            return 0

        cummax = self.equity.cummax()
        is_drawdown = self.equity < cummax

        # Find groups of consecutive drawdown periods
        drawdown_groups = (~is_drawdown).cumsum()
        max_duration = 0

        for group in drawdown_groups[is_drawdown].unique():
            group_size = len(drawdown_groups[drawdown_groups == group])
            max_duration = max(max_duration, group_size)

        return max_duration

    def drawdown_series(self) -> pd.Series:
        """Get drawdown series"""
        if len(self.equity) < 2:
            return pd.Series([0.0])

        cummax = self.equity.cummax()
        return (self.equity - cummax) / cummax

    def win_rate(self) -> float:
        """Calculate win rate from trades"""
        if self.trades is None or len(self.trades) == 0:
            return 0.0

        winning_trades = (self.trades['pnl'] > 0).sum()
        total_trades = len(self.trades)

        return winning_trades / total_trades if total_trades > 0 else 0.0

    def profit_factor(self) -> float:
        """Calculate profit factor"""
        if self.trades is None or len(self.trades) == 0:
            return 0.0

        gross_profit = self.trades[self.trades['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(self.trades[self.trades['pnl'] < 0]['pnl'].sum())

        if gross_loss == 0:
            return float('inf') if gross_profit > 0 else 0.0

        return gross_profit / gross_loss

    def expectancy(self) -> float:
        """Calculate trade expectancy"""
        if self.trades is None or len(self.trades) == 0:
            return 0.0

        return self.trades['pnl'].mean()

    def avg_trade_return(self) -> float:
        """Calculate average trade return percentage"""
        if self.trades is None or len(self.trades) == 0:
            return 0.0

        return self.trades['pnl_pct'].mean()

    def value_at_risk(self, confidence: float = 0.95) -> float:
        """
        Calculate Value at Risk (VaR).

        VaR is the maximum expected loss at a given confidence level.
        """
        if len(self.returns) < 2:
            return 0.0

        return np.percentile(self.returns, (1 - confidence) * 100)

    def conditional_var(self, confidence: float = 0.95) -> float:
        """
        Calculate Conditional Value at Risk (CVaR).

        CVaR is the expected loss beyond VaR.
        """
        if len(self.returns) < 2:
            return 0.0

        var = self.value_at_risk(confidence)
        return self.returns[self.returns <= var].mean()

    def tail_ratio(self) -> float:
        """Calculate tail ratio (95th percentile / 5th percentile)"""
        if len(self.returns) < 20:
            return 0.0

        percentile_95 = np.percentile(self.returns, 95)
        percentile_5 = np.percentile(self.returns, 5)

        if percentile_5 == 0:
            return 0.0

        return abs(percentile_95 / percentile_5)

    def skewness(self) -> float:
        """Calculate returns skewness"""
        if len(self.returns) < 3:
            return 0.0
        return stats.skew(self.returns)

    def kurtosis(self) -> float:
        """Calculate returns kurtosis (excess)"""
        if len(self.returns) < 4:
            return 0.0
        return stats.kurtosis(self.returns)

    # =========================================================================
    # COMPARISON METHODS
    # =========================================================================

    def compare_to_benchmark(
        self,
        benchmark_returns: pd.Series
    ) -> Dict[str, float]:
        """
        Compare strategy to benchmark.

        Args:
            benchmark_returns: Series of benchmark returns

        Returns:
            Dict with comparison metrics
        """
        # Align returns
        aligned_strategy = self.returns.reindex(benchmark_returns.index).dropna()
        aligned_benchmark = benchmark_returns.reindex(aligned_strategy.index)

        # Beta
        covariance = aligned_strategy.cov(aligned_benchmark)
        benchmark_variance = aligned_benchmark.var()

        beta = covariance / benchmark_variance if benchmark_variance > 0 else 0.0

        # Alpha (annualized)
        strategy_return = self.annualized_return()
        benchmark_return = (1 + aligned_benchmark).prod() ** (252 / len(aligned_benchmark)) - 1
        alpha = strategy_return - (benchmark_return + beta * (strategy_return - benchmark_return))

        # Information Ratio
        active_returns = aligned_strategy - aligned_benchmark
        tracking_error = active_returns.std() * np.sqrt(252)
        information_ratio = (active_returns.mean() * 252) / tracking_error if tracking_error > 0 else 0.0

        # R-squared
        correlation = aligned_strategy.corr(aligned_benchmark)
        r_squared = correlation ** 2

        return {
            'beta': beta,
            'alpha': alpha,
            'information_ratio': information_ratio,
            'correlation': correlation,
            'r_squared': r_squared
        }

    # =========================================================================
    # REPORTING
    # =========================================================================

    def generate_report(
        self,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252
    ) -> str:
        """Generate comprehensive performance report"""
        metrics = self.calculate_all_metrics(risk_free_rate, periods_per_year)

        report = f"""
╔══════════════════════════════════════════════════════════════╗
║               PERFORMANCE ANALYSIS REPORT                   ║
╠══════════════════════════════════════════════════════════════╣
║ RETURN METRICS                                              ║
║   Total Return:          {metrics.total_return*100:>10.2f}%                       ║
║   Annualized Return:     {metrics.annualized_return*100:>10.2f}%                       ║
╠══════════════════════════════════════════════════════════════╣
║ RISK METRICS                                                 ║
║   Volatility:            {metrics.volatility*100:>10.2f}%                       ║
║   Sharpe Ratio:          {metrics.sharpe_ratio:>10.2f}                         ║
║   Sortino Ratio:         {metrics.sortino_ratio:>10.2f}                         ║
║   Calmar Ratio:          {metrics.calmar_ratio:>10.2f}                         ║
║   Max Drawdown:          {metrics.max_drawdown*100:>10.2f}%                       ║
║   VaR (95%):             {metrics.var_95*100:>10.2f}%                       ║
║   CVaR (95%):            {metrics.cvar_95*100:>10.2f}%                       ║
╠══════════════════════════════════════════════════════════════╣
║ TRADE METRICS                                               ║
║   Win Rate:              {metrics.win_rate*100:>10.2f}%                       ║
║   Profit Factor:         {metrics.profit_factor:>10.2f}                         ║
║   Expectancy:            ${metrics.expectancy:>10.2f}                       ║
║   Avg Trade Return:      {metrics.avg_trade_return:>10.2f}%                       ║
╚══════════════════════════════════════════════════════════════╝
"""
        return report


class MonteCarloSimulator:
    """
    Monte Carlo simulation for strategy analysis.
    """

    def __init__(
        self,
        returns: pd.Series,
        initial_capital: float = 10000.0,
        n_simulations: int = 1000
    ):
        """
        Initialize simulator.

        Args:
            returns: Historical returns
            initial_capital: Starting capital
            n_simulations: Number of simulations
        """
        self.returns = returns
        self.initial_capital = initial_capital
        self.n_simulations = n_simulations

    def simulate(
        self,
        n_periods: int = 252
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Monte Carlo simulation.

        Args:
            n_periods: Number of periods to simulate

        Returns:
            Tuple of (final_values, equity_curves)
        """
        # Bootstrap sampling for simulation
        equity_curves = np.zeros((self.n_simulations, n_periods + 1))
        equity_curves[:, 0] = self.initial_capital

        for sim in range(self.n_simulations):
            for period in range(1, n_periods + 1):
                # Random return from historical distribution
                random_return = np.random.choice(self.returns)
                equity_curves[sim, period] = (
                    equity_curves[sim, period - 1] * (1 + random_return)
                )

        final_values = equity_curves[:, -1]

        return final_values, equity_curves

    def get_statistics(self) -> Dict[str, float]:
        """Get simulation statistics"""
        final_values, _ = self.simulate()

        return {
            'mean': np.mean(final_values),
            'median': np.median(final_values),
            'std': np.std(final_values),
            'min': np.min(final_values),
            'max': np.max(final_values),
            'percentile_5': np.percentile(final_values, 5),
            'percentile_25': np.percentile(final_values, 25),
            'percentile_75': np.percentile(final_values, 75),
            'percentile_95': np.percentile(final_values, 95),
            'prob_profit': (final_values > self.initial_capital).mean(),
            'prob_loss_20pct': (final_values < self.initial_capital * 0.8).mean()
        }


def calculate_metrics(equity_curve: pd.Series, trades: Optional[pd.DataFrame] = None) -> Dict:
    """Convenience function to calculate all metrics"""
    analyzer = PerformanceAnalyzer(equity_curve, trades)
    metrics = analyzer.calculate_all_metrics()

    return {
        'total_return': metrics.total_return,
        'annualized_return': metrics.annualized_return,
        'volatility': metrics.volatility,
        'sharpe_ratio': metrics.sharpe_ratio,
        'sortino_ratio': metrics.sortino_ratio,
        'calmar_ratio': metrics.calmar_ratio,
        'max_drawdown': metrics.max_drawdown,
        'win_rate': metrics.win_rate,
        'profit_factor': metrics.profit_factor,
        'expectancy': metrics.expectancy
    }
