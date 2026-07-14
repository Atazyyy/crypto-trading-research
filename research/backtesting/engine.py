"""
Advanced Backtesting Engine - Vectorized and Event-Driven
Supports multiple strategies, position management, and comprehensive analytics
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
from loguru import logger

from core.logger import backtest_logger


class OrderType(Enum):
    """Order types supported"""
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"


@dataclass
class Trade:
    """Represents a single trade"""
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: float
    side: str  # 'long' or 'short'
    pnl: float
    pnl_pct: float
    commission: float
    slippage: float
    holding_period: int  # in periods


@dataclass
class Position:
    """Current position state"""
    side: str = "flat"
    quantity: float = 0.0
    entry_price: float = 0.0
    entry_time: Optional[datetime] = None
    unrealized_pnl: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


@dataclass
class BacktestStats:
    """Backtest performance statistics"""
    # Returns
    total_return: float = 0.0
    annualized_return: float = 0.0
    total_profit: float = 0.0
    total_loss: float = 0.0

    # Risk metrics
    volatility: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration: int = 0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0

    # Trade metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    avg_trade_return: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    avg_holding_period: float = 0.0

    # Risk-adjusted
    risk_reward_ratio: float = 0.0
    recovery_factor: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {k: v for k, v in self.__dict__.items()}


class BacktestEngine:
    """
    Professional-grade backtesting engine with:
    - Vectorized and event-driven modes
    - Multiple order types
    - Position management
    - Commission and slippage modeling
    - Comprehensive analytics
    """

    def __init__(
        self,
        initial_capital: float = 10000.0,
        commission: float = 0.001,  # 0.1%
        slippage: float = 0.0005,   # 0.05%
        leverage: float = 1.0,
        risk_free_rate: float = 0.0
    ):
        """
        Initialize backtesting engine.

        Args:
            initial_capital: Starting capital
            commission: Commission per trade (as decimal)
            slippage: Slippage per trade (as decimal)
            leverage: Trading leverage
            risk_free_rate: Risk-free rate for Sharpe calculation
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.leverage = leverage
        self.risk_free_rate = risk_free_rate

        # State
        self.capital = initial_capital
        self.current_position = Position()
        self.equity_curve: List[float] = []
        self.trades: List[Trade] = []
        self.orders: List[Dict] = []
        self.daily_returns: List[float] = []

        # Counters
        self.current_bar = 0
        self.trade_count = 0

        # Performance
        self.stats = BacktestStats()
        self.equity_df: Optional[pd.DataFrame] = None

        backtest_logger.info(
            f"BacktestEngine initialized: capital=${initial_capital}, "
            f"commission={commission*100}%, slippage={slippage*100}%"
        )

    def reset(self):
        """Reset engine state"""
        self.capital = self.initial_capital
        self.current_position = Position()
        self.equity_curve = []
        self.trades = []
        self.orders = []
        self.daily_returns = []
        self.current_bar = 0
        self.trade_count = 0
        self.stats = BacktestStats()
        self.equity_df = None

    # =========================================================================
    # POSITION MANAGEMENT
    # =========================================================================

    def open_position(
        self,
        price: float,
        quantity: float,
        side: str,
        timestamp: datetime,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None
    ) -> bool:
        """
        Open a new position.

        Args:
            price: Entry price
            quantity: Position size
            side: 'long' or 'short'
            timestamp: Entry time
            stop_loss: Optional stop loss price
            take_profit: Optional take profit price

        Returns:
            True if position opened successfully
        """
        if self.current_position.side != "flat":
            backtest_logger.warning("Cannot open position: already in position")
            return False

        # Calculate position value and cost
        position_value = price * quantity
        cost = position_value * (self.commission + self.slippage)

        # Check capital
        if cost > self.capital:
            backtest_logger.warning(f"Insufficient capital: need ${cost:.2f}, have ${self.capital:.2f}")
            return False

        # Update position
        self.current_position = Position(
            side=side,
            quantity=quantity,
            entry_price=price,
            entry_time=timestamp,
            stop_loss=stop_loss,
            take_profit=take_profit
        )

        # Deduct cost from capital
        self.capital -= cost

        self.orders.append({
            'type': 'entry',
            'side': side,
            'price': price,
            'quantity': quantity,
            'timestamp': timestamp,
            'cost': cost
        })

        backtest_logger.debug(
            f"Opened {side} position: qty={quantity}, price={price}, cost={cost:.2f}"
        )
        return True

    def close_position(
        self,
        price: float,
        timestamp: datetime
    ) -> Optional[Trade]:
        """
        Close current position.

        Args:
            price: Exit price
            timestamp: Exit time

        Returns:
            Trade object if closed, None otherwise
        """
        if self.current_position.side == "flat":
            backtest_logger.warning("Cannot close position: not in position")
            return None

        pos = self.current_position

        # Calculate PnL
        if pos.side == "long":
            pnl = (price - pos.entry_price) * pos.quantity
        else:  # short
            pnl = (pos.entry_price - price) * pos.quantity

        # Calculate costs
        exit_cost = price * pos.quantity * (self.commission + self.slippage)

        # Total PnL
        total_pnl = pnl - exit_cost

        # Update capital
        self.capital += total_pnl + pos.entry_price * pos.quantity

        # Create trade record
        trade = Trade(
            entry_time=pos.entry_time,
            exit_time=timestamp,
            entry_price=pos.entry_price,
            exit_price=price,
            quantity=pos.quantity,
            side=pos.side,
            pnl=total_pnl,
            pnl_pct=total_pnl / (pos.entry_price * pos.quantity) * 100,
            commission=pos.entry_price * pos.quantity * self.commission + exit_cost,
            slippage=pos.entry_price * pos.quantity * self.slippage,
            holding_period=(self.current_bar - len([t for t in self.trades if t.exit_time is None]))
        )

        self.trades.append(trade)
        self.trade_count += 1

        # Reset position
        self.current_position = Position()

        self.orders.append({
            'type': 'exit',
            'price': price,
            'timestamp': timestamp,
            'pnl': total_pnl,
            'pnl_pct': trade.pnl_pct
        })

        backtest_logger.debug(
            f"Closed {trade.side} trade: pnl=${total_pnl:.2f} ({trade.pnl_pct:.2f}%)"
        )

        return trade

    def check_stops(self, high: float, low: float, timestamp: datetime) -> Optional[Trade]:
        """Check if stop loss or take profit triggered"""
        if self.current_position.side == "flat":
            return None

        pos = self.current_position

        # Check stop loss
        if pos.stop_loss:
            if pos.side == "long" and low <= pos.stop_loss:
                return self.close_position(pos.stop_loss, timestamp)
            elif pos.side == "short" and high >= pos.stop_loss:
                return self.close_position(pos.stop_loss, timestamp)

        # Check take profit
        if pos.take_profit:
            if pos.side == "long" and high >= pos.take_profit:
                return self.close_position(pos.take_profit, timestamp)
            elif pos.side == "short" and low <= pos.take_profit:
                return self.close_position(pos.take_profit, timestamp)

        return None

    # =========================================================================
    # VECTORIZED BACKTEST
    # =========================================================================

    def run_vectorized(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        initial_capital: Optional[float] = None,
        position_size_pct: float = 1.0  # 100% of capital per trade
    ) -> pd.DataFrame:
        """
        Run vectorized backtest using pre-computed signals.

        Args:
            df: OHLCV data
            signals: Trading signals (-1, 0, 1)
            initial_capital: Override initial capital
            position_size_pct: Percentage of capital per trade (0.0 to 1.0)

        Returns:
            DataFrame with backtest results
        """
        if initial_capital:
            self.initial_capital = initial_capital
            self.capital = initial_capital

        capital = self.initial_capital
        position = 0  # 0 = flat, 1 = long, -1 = short
        equity = [capital]
        trades = []

        entry_price = 0.0
        entry_time = None
        entry_quantity = 0.0  # Number of units
        position_cost = 0.0   # Capital used for position

        for i in range(1, len(df)):
            current_price = df['close'].iloc[i]
            signal = signals.iloc[i] if i < len(signals) else 0

            # Calculate current position value
            if position != 0 and entry_quantity > 0:
                if position == 1:
                    current_value = entry_quantity * current_price
                else:
                    current_value = entry_quantity * entry_price + entry_quantity * (entry_price - current_price)
                unrealized_pnl = current_value - position_cost
                equity.append(capital + unrealized_pnl + position_cost)
            else:
                equity.append(capital)

            # Signal logic - Enter position
            if signal == 1 and position == 0:
                # Enter long
                position = 1
                entry_price = current_price * (1 + self.slippage)

                # Calculate quantity based on position size percentage
                available_capital = capital * position_size_pct
                position_cost = available_capital  # Capital allocated
                entry_quantity = available_capital / entry_price  # Units bought

                # Deduct commission
                commission_cost = position_cost * self.commission
                capital -= commission_cost

                entry_time = df.index[i]

            elif signal == -1 and position == 0:
                # Enter short
                position = -1
                entry_price = current_price * (1 - self.slippage)

                # Calculate position size
                available_capital = capital * position_size_pct
                position_cost = available_capital  # Margin required
                entry_quantity = available_capital / entry_price  # Units shorted

                # Deduct commission
                commission_cost = position_cost * self.commission
                capital -= commission_cost

                entry_time = df.index[i]

            # Exit position
            elif signal == 0 and position != 0:
                # Exit at market price
                if position == 1:
                    exit_price = current_price * (1 - self.slippage)
                else:
                    exit_price = current_price * (1 + self.slippage)

                # Calculate PnL
                if position == 1:
                    # Long: profit when exit > entry
                    pnl = (exit_price - entry_price) * entry_quantity
                else:
                    # Short: profit when exit < entry
                    pnl = (entry_price - exit_price) * entry_quantity

                # Deduct exit commission
                exit_commission = pnl * self.commission if pnl > 0 else abs(pnl) * self.commission
                pnl -= exit_commission

                # Update capital
                capital += pnl

                # Calculate pnl percentage
                pnl_pct = (pnl / position_cost) * 100 if position_cost > 0 else 0

                trades.append({
                    'entry_time': entry_time,
                    'exit_time': df.index[i],
                    'side': 'long' if position == 1 else 'short',
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'quantity': entry_quantity,
                    'pnl': pnl,
                    'pnl_pct': pnl_pct,
                    'commission': exit_commission,
                    'holding_period': i
                })

                position = 0
                entry_quantity = 0.0
                position_cost = 0.0

        # Close any open position at the end
        if position != 0:
            final_price = df['close'].iloc[-1]

            if position == 1:
                exit_price = final_price * (1 - self.slippage)
            else:
                exit_price = final_price * (1 + self.slippage)

            if position == 1:
                pnl = (exit_price - entry_price) * entry_quantity
            else:
                pnl = (entry_price - exit_price) * entry_quantity

            pnl -= abs(pnl) * self.commission

            trades.append({
                'entry_time': entry_time,
                'exit_time': df.index[-1],
                'side': 'long' if position == 1 else 'short',
                'entry_price': entry_price,
                'exit_price': exit_price,
                'quantity': entry_quantity,
                'pnl': pnl,
                'pnl_pct': (pnl / position_cost) * 100 if position_cost > 0 else 0,
                'commission': abs(pnl) * self.commission,
                'holding_period': len(df) - 1
            })

            capital += pnl

        # Calculate final equity
        final_capital = equity[-1]

        # Create results DataFrame
        results = pd.DataFrame({
            'equity': equity
        }, index=df.index[:len(equity)])

        results['returns'] = results['equity'].pct_change()
        results['drawdown'] = results['equity'] / results['equity'].cummax() - 1

        self.equity_df = results
        self.equity_curve = equity
        self.trades = trades
        self.capital = final_capital

        return results

    # =========================================================================
    # EVENT-DRIVEN BACKTEST
    # =========================================================================

    def run_event_driven(
        self,
        df: pd.DataFrame,
        strategy_func: Callable,
        **strategy_params
    ) -> BacktestStats:
        """
        Run event-driven backtest with a strategy function.

        Args:
            df: OHLCV data
            strategy_func: Function that generates signals
            **strategy_params: Parameters for strategy function

        Returns:
            BacktestStats object
        """
        self.reset()

        for i in range(len(df)):
            self.current_bar = i
            current_row = df.iloc[i]
            timestamp = df.index[i]

            # Get signals from strategy
            signal = strategy_func(df.iloc[:i+1], **strategy_params)

            # Check stops first
            trade = self.check_stops(
                current_row['high'],
                current_row['low'],
                timestamp
            )

            # Update unrealized PnL
            if self.current_position.side != "flat":
                if self.current_position.side == "long":
                    self.current_position.unrealized_pnl = (
                        (current_row['close'] - self.current_position.entry_price) *
                        self.current_position.quantity
                    )
                else:
                    self.current_position.unrealized_pnl = (
                        (self.current_position.entry_price - current_row['close']) *
                        self.current_position.quantity
                    )

            # Calculate current equity
            current_equity = self.capital + self.current_position.unrealized_pnl
            if self.current_position.side != "flat":
                current_equity += self.current_position.entry_price * self.current_position.quantity

            self.equity_curve.append(current_equity)

            # Execute signals
            if signal == 1 and self.current_position.side == "flat":
                # Buy signal
                quantity = self.calculate_position_size(
                    current_row['close'],
                    risk_pct=0.02  # 2% risk
                )
                self.open_position(
                    price=current_row['close'] * (1 + self.slippage),
                    quantity=quantity,
                    side='long',
                    timestamp=timestamp,
                    stop_loss=current_row['close'] * 0.98,  # 2% stop
                    take_profit=current_row['close'] * 1.04  # 4% take profit
                )

            elif signal == -1 and self.current_position.side == "flat":
                # Sell signal
                quantity = self.calculate_position_size(
                    current_row['close'],
                    risk_pct=0.02
                )
                self.open_position(
                    price=current_row['close'] * (1 - self.slippage),
                    quantity=quantity,
                    side='short',
                    timestamp=timestamp,
                    stop_loss=current_row['close'] * 1.02,
                    take_profit=current_row['close'] * 0.96
                )

            elif signal == 0 and self.current_position.side != "flat":
                # Close position
                self.close_position(
                    price=current_row['close'],
                    timestamp=timestamp
                )

        # Close any open position at the end
        if self.current_position.side != "flat":
            last_row = df.iloc[-1]
            self.close_position(last_row['close'], df.index[-1])

        # Calculate statistics
        self.calculate_statistics(df)

        return self.stats

    def calculate_position_size(
        self,
        price: float,
        risk_pct: float = 0.02
    ) -> float:
        """Calculate position size based on risk"""
        risk_amount = self.capital * risk_pct
        position_value = self.capital * self.leverage
        return position_value / price

    # =========================================================================
    # STATISTICS CALCULATION
    # =========================================================================

    def calculate_statistics(self, df: pd.DataFrame) -> BacktestStats:
        """Calculate comprehensive performance statistics"""
        if not self.equity_curve:
            return self.stats

        equity = pd.Series(self.equity_curve)

        # Basic metrics
        self.stats.total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        self.stats.total_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        self.stats.total_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))

        # Trade metrics
        self.stats.total_trades = len(self.trades)
        self.stats.winning_trades = len([t for t in self.trades if t.pnl > 0])
        self.stats.losing_trades = len([t for t in self.trades if t.pnl <= 0])

        if self.stats.total_trades > 0:
            self.stats.win_rate = self.stats.winning_trades / self.stats.total_trades

        if self.stats.winning_trades > 0:
            self.stats.avg_win = self.stats.total_profit / self.stats.winning_trades

        if self.stats.losing_trades > 0:
            self.stats.avg_loss = self.stats.total_loss / self.stats.losing_trades

        if self.stats.avg_loss != 0:
            self.stats.profit_factor = self.stats.total_profit / self.stats.total_loss

        # Average trade
        if self.stats.total_trades > 0:
            self.stats.avg_trade_return = self.stats.total_return / self.stats.total_trades
            self.stats.expectancy = (
                (self.stats.win_rate * self.stats.avg_win) -
                ((1 - self.stats.win_rate) * self.stats.avg_loss)
            )

        # Annualized return
        days = (df.index[-1] - df.index[0]).days
        if days > 0:
            self.stats.annualized_return = (
                (1 + self.stats.total_return) ** (365 / days)
            ) - 1

        # Volatility and risk metrics
        returns = equity.pct_change().dropna()

        if len(returns) > 0:
            self.stats.volatility = returns.std() * np.sqrt(365)  # Annualized

            # Sharpe Ratio
            if self.stats.volatility > 0:
                self.stats.sharpe_ratio = (
                    (self.stats.annualized_return - self.risk_free_rate) /
                    self.stats.volatility
                )

            # Sortino Ratio
            downside_returns = returns[returns < 0]
            if len(downside_returns) > 0:
                downside_std = downside_returns.std() * np.sqrt(365)
                if downside_std > 0:
                    self.stats.sortino_ratio = (
                        (self.stats.annualized_return - self.risk_free_rate) /
                        downside_std
                    )

        # Maximum Drawdown
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        self.stats.max_drawdown = drawdown.min()

        # Calmar Ratio
        if abs(self.stats.max_drawdown) > 0:
            self.stats.calmar_ratio = self.stats.annualized_return / abs(self.stats.max_drawdown)

        # Drawdown duration
        is_drawdown = equity < equity.cummax()
        drawdown_groups = (~is_drawdown).cumsum()
        max_duration = 0
        for group in drawdown_groups[is_drawdown].unique():
            duration = len(drawdown_groups[drawdown_groups == group])
            max_duration = max(max_duration, duration)
        self.stats.max_drawdown_duration = max_duration

        # Risk-Reward Ratio
        if self.stats.avg_loss > 0:
            self.stats.risk_reward_ratio = self.stats.avg_win / self.stats.avg_loss

        # Recovery Factor
        if abs(self.stats.max_drawdown) > 0:
            self.stats.recovery_factor = self.stats.total_return / abs(self.stats.max_drawdown)

        backtest_logger.info(f"Backtest completed: {self.stats.total_trades} trades, "
                           f"Win Rate: {self.stats.win_rate*100:.1f}%, "
                           f"Sharpe: {self.stats.sharpe_ratio:.2f}")

        return self.stats

    # =========================================================================
    # WALK-FORWARD ANALYSIS
    # =========================================================================

    def walk_forward_optimize(
        self,
        df: pd.DataFrame,
        strategy_func: Callable,
        param_grid: Dict[str, List],
        train_window: int = 252,  # ~1 year of daily data
        test_window: int = 63,     # ~3 months
        step: int = 21             # Monthly step
    ) -> pd.DataFrame:
        """
        Walk-forward optimization.

        Args:
            df: DataFrame with OHLCV data
            strategy_func: Strategy function
            param_grid: Parameter grid to optimize
            train_window: Training window size
            test_window: Testing window size
            step: Step size between windows

        Returns:
            DataFrame with optimization results
        """
        results = []

        for train_end in range(train_window, len(df) - test_window, step):
            train_start = train_end - train_window
            test_end = min(train_end + test_window, len(df))

            train_df = df.iloc[train_start:train_end]
            test_df = df.iloc[train_end:test_end]

            # Optimize on training data
            best_params = self._grid_search(train_df, strategy_func, param_grid)

            # Test on out-of-sample data
            self.reset()
            stats = self.run_event_driven(
                test_df,
                strategy_func,
                **{**best_params}
            )

            results.append({
                'train_start': train_df.index[0],
                'train_end': train_df.index[-1],
                'test_start': test_df.index[0],
                'test_end': test_df.index[-1],
                'params': best_params,
                'train_sharpe': self._quick_sharpe(train_df),
                'test_sharpe': stats.sharpe_ratio,
                'test_return': stats.total_return,
                'test_win_rate': stats.win_rate,
                'test_trades': stats.total_trades
            })

        return pd.DataFrame(results)

    def _grid_search(
        self,
        df: pd.DataFrame,
        strategy_func: Callable,
        param_grid: Dict[str, List]
    ) -> Dict:
        """Simple grid search optimization"""
        from itertools import product

        best_sharpe = -np.inf
        best_params = {}

        # Generate all combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())

        for combo in product(*values):
            params = dict(zip(keys, combo))

            self.reset()
            stats = self.run_event_driven(df, strategy_func, **params)

            if stats.sharpe_ratio > best_sharpe:
                best_sharpe = stats.sharpe_ratio
                best_params = params

        return best_params

    def _quick_sharpe(self, df: pd.DataFrame) -> float:
        """Quick Sharpe calculation"""
        returns = df['close'].pct_change().dropna()
        if len(returns) > 0:
            return returns.mean() / returns.std() * np.sqrt(252)
        return 0.0

    # =========================================================================
    # EXPORT AND REPORTING
    # =========================================================================

    def get_equity_curve(self) -> pd.Series:
        """Get equity curve as Series"""
        if self.equity_df is not None:
            return self.equity_df['equity']
        return pd.Series(self.equity_curve)

    def get_trades_df(self) -> pd.DataFrame:
        """Get trades as DataFrame"""
        if not self.trades:
            return pd.DataFrame()

        # Handle both Trade dataclass and dict formats
        def extract_trade(t):
            if isinstance(t, dict):
                return t
            else:
                return {
                    'entry_time': t.entry_time,
                    'exit_time': t.exit_time,
                    'side': t.side,
                    'entry_price': t.entry_price,
                    'exit_price': t.exit_price,
                    'quantity': t.quantity,
                    'pnl': t.pnl,
                    'pnl_pct': t.pnl_pct,
                    'commission': t.commission,
                    'holding_period': t.holding_period
                }

        return pd.DataFrame([extract_trade(t) for t in self.trades])

    def get_results_summary(self) -> Dict:
        """Get comprehensive results summary"""
        return {
            'initial_capital': self.initial_capital,
            'final_capital': self.capital,
            'total_return': f"{self.stats.total_return*100:.2f}%",
            'annualized_return': f"{self.stats.annualized_return*100:.2f}%",
            'sharpe_ratio': f"{self.stats.sharpe_ratio:.2f}",
            'sortino_ratio': f"{self.stats.sortino_ratio:.2f}",
            'max_drawdown': f"{self.stats.max_drawdown*100:.2f}%",
            'win_rate': f"{self.stats.win_rate*100:.2f}%",
            'profit_factor': f"{self.stats.profit_factor:.2f}",
            'total_trades': self.stats.total_trades,
            'avg_trade': f"${self.stats.avg_trade_return:.2f}",
            'trades': self.get_trades_df()
        }

    def save_results(self, filepath: str):
        """Save backtest results to file"""
        results = {
            'config': {
                'initial_capital': self.initial_capital,
                'commission': self.commission,
                'slippage': self.slippage,
                'leverage': self.leverage
            },
            'stats': self.stats.to_dict(),
            'equity_curve': self.equity_curve,
            'trades': [
                {
                    'entry_time': t.entry_time.isoformat() if t.entry_time else None,
                    'exit_time': t.exit_time.isoformat() if t.exit_time else None,
                    'entry_price': t.entry_price,
                    'exit_price': t.exit_price,
                    'quantity': t.quantity,
                    'side': t.side,
                    'pnl': t.pnl,
                    'pnl_pct': t.pnl_pct
                }
                for t in self.trades
            ]
        }

        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)

        backtest_logger.info(f"Results saved to {filepath}")


# Factory function
def create_backtest_engine(**kwargs) -> BacktestEngine:
    """Create and return a backtest engine"""
    return BacktestEngine(**kwargs)
