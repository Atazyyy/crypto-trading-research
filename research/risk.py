"""
Position Sizing Module
Different position sizing strategies for risk management
"""

import numpy as np
from typing import Dict, Optional
from loguru import logger


class PositionSizer:
    """
    Position Sizing Calculator.

    Various methods to calculate position size based on risk management rules.
    """

    @staticmethod
    def fixed_amount(
        capital: float,
        amount: float,
        price: float
    ) -> float:
        """
        Fixed amount position sizing.

        Args:
            capital: Total capital
            amount: Fixed dollar amount per trade
            price: Entry price

        Returns:
            Number of units to buy/sell
        """
        position_value = min(amount, capital)
        return position_value / price

    @staticmethod
    def fixed_percent(
        capital: float,
        percent: float,
        price: float
    ) -> float:
        """
        Fixed percentage of capital.

        Args:
            capital: Total capital
            percent: Percentage (0.0 to 1.0)
            price: Entry price

        Returns:
            Number of units
        """
        position_value = capital * percent
        return position_value / price

    @staticmethod
    def kelly_criterion(
        capital: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        fraction: float = 0.25,
        max_percent: float = 0.25
    ) -> float:
        """
        Kelly Criterion position sizing.

        Formula: f = (p * b - q) / b
        where:
            f = fraction of capital to bet
            p = probability of winning
            q = probability of losing = 1-p
            b = odds received on the bet

        Args:
            capital: Total capital
            win_rate: Historical win rate (0.0 to 1.0)
            avg_win: Average winning amount
            avg_loss: Average losing amount
            fraction: Kelly fraction multiplier (recommend 0.25 for safety)
            max_percent: Maximum position size (e.g., 0.25 = 25%)

        Returns:
            Fraction of capital to risk (0.0 to max_percent)
        """
        if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
            return 0.0

        # Calculate win/loss ratio
        win_loss_ratio = avg_win / avg_loss

        # Kelly formula
        kelly = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio

        # Apply fraction and cap
        position_fraction = kelly * fraction

        # Cap at maximum
        position_fraction = min(position_fraction, max_percent)

        # Don't go negative
        position_fraction = max(0, position_fraction)

        return position_fraction

    @staticmethod
    def atr_based(
        capital: float,
        price: float,
        atr: float,
        risk_percent: float = 0.02,
        risk_multiplier: float = 2.0
    ) -> Dict[str, float]:
        """
        ATR-based position sizing with stop loss.

        Calculates position size based on how far the stop loss is from entry.

        Args:
            capital: Total capital
            price: Entry price
            atr: Average True Range value
            risk_percent: Percentage of capital to risk (e.g., 0.02 = 2%)
            risk_multiplier: ATR multiplier for stop loss

        Returns:
            Dict with position size, stop loss, and take profit
        """
        # Calculate risk amount in dollars
        risk_amount = capital * risk_percent

        # Stop loss distance (in price units)
        stop_distance = atr * risk_multiplier

        # Position size that fits our risk
        position_size = risk_amount / stop_distance

        # Ensure we have enough capital
        max_position_value = capital
        position_value = min(position_size * price, max_position_value)
        actual_position_size = position_value / price

        # Calculate stop loss and take profit
        stop_loss = price - stop_distance
        take_profit = price + (stop_distance * 2)  # 1:2 risk:reward

        return {
            'quantity': actual_position_size,
            'position_value': position_value,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'risk_amount': risk_amount,
            'risk_percent': risk_percent
        }

    @staticmethod
    def volatility_adjusted(
        capital: float,
        price: float,
        volatility: float,
        target_volatility: float = 0.15,
        max_position: float = 0.25
    ) -> float:
        """
        Volatility-adjusted position sizing.

        Adjusts position size inversely to volatility to maintain
        consistent portfolio volatility.

        Args:
            capital: Total capital
            price: Entry price
            volatility: Asset volatility (std dev of returns)
            target_volatility: Target portfolio volatility
            max_position: Maximum position size

        Returns:
            Position fraction of capital
        """
        if volatility <= 0:
            return max_position

        # Volatility scaling
        vol_scalar = target_volatility / volatility

        # Position size
        position_size = min(vol_scalar, max_position)

        return max(0, position_size)

    @staticmethod
    def pyramidal(
        capital: float,
        price: float,
        base_position: float,
        pyramid_count: int,
        current_count: int,
        increment: float = 0.25
    ) -> float:
        """
        Pyramidal position sizing.

        Adds to winning positions incrementally.

        Args:
            capital: Total capital
            price: Entry price
            base_position: Initial position size
            pyramid_count: Total pyramid levels
            current_count: Current pyramid level (0-indexed)
            increment: Size increase per level (fraction)

        Returns:
            Position size for this level
        """
        if current_count == 0:
            return base_position

        # Increase size for each level
        multiplier = 1 + (increment * current_count)
        position = base_position * multiplier

        return min(position, capital)

    @staticmethod
    def shark fin(
        capital: float,
        price: float,
        atr: float,
        risk_per_trade: float = 0.01,
        max_risk: float = 0.05,
        profit_target_multiplier: float = 3.0
    ) -> Dict[str, float]:
        """
        Shark Fin position sizing with dynamic stops.

        - Small initial position
        - Tight stop loss
        - Profit target at 2-3x ATR

        Args:
            capital: Total capital
            price: Entry price
            atr: Average True Range
            risk_per_trade: Base risk percentage
            max_risk: Maximum total risk
            profit_target_multiplier: ATR multiplier for profit target

        Returns:
            Dict with position details
        """
        risk_amount = capital * risk_per_trade

        # Stop loss at 0.5x ATR
        stop_distance = atr * 0.5
        stop_loss = price - stop_distance

        # Position size
        position_size = risk_amount / stop_distance
        position_value = position_size * price

        # Cap if too large
        if position_value > capital * max_risk:
            position_size = (capital * max_risk) / price
            position_value = position_size * price

        # Profit target at 2-3x ATR
        take_profit = price + (atr * profit_target_multiplier)

        return {
            'quantity': position_size,
            'position_value': position_value,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'risk_amount': risk_amount,
            'risk_reward': profit_target_multiplier / 0.5  # R:R ratio
        }


class RiskManager:
    """
    Comprehensive Risk Manager.

    Handles position sizing, stop losses, and overall portfolio risk.
    """

    def __init__(
        self,
        max_portfolio_risk: float = 0.06,  # Max 6% portfolio risk
        max_position_size: float = 0.25,    # Max 25% in one position
        max_correlated_positions: int = 3,   # Max similar positions
        max_daily_loss: float = 0.05        # Max 5% daily loss
    ):
        """
        Initialize risk manager.

        Args:
            max_portfolio_risk: Maximum portfolio risk per trade
            max_position_size: Maximum single position size
            max_correlated_positions: Max positions in correlated assets
            max_daily_loss: Maximum acceptable daily loss
        """
        self.max_portfolio_risk = max_portfolio_risk
        self.max_position_size = max_position_size
        self.max_correlated_positions = max_correlated_positions
        self.max_daily_loss = max_daily_loss

        # Tracking
        self.daily_pnl = 0.0
        self.daily_trades = []
        self.open_positions = []

    def calculate_position_size(
        self,
        capital: float,
        price: float,
        stop_loss: float,
        method: str = 'fixed_percent',
        **kwargs
    ) -> Dict[str, float]:
        """
        Calculate position size with risk management.

        Args:
            capital: Total capital
            price: Entry price
            stop_loss: Stop loss price
            method: Position sizing method
            **kwargs: Method-specific parameters

        Returns:
            Dict with position details
        """
        # Calculate max position value based on stop loss risk
        stop_distance = abs(price - stop_loss)

        if method == 'fixed_percent':
            percent = kwargs.get('percent', 0.1)
            position_size = PositionSizer.fixed_percent(capital, percent, price)

        elif method == 'atr_based':
            atr = kwargs.get('atr', stop_distance)
            risk_pct = kwargs.get('risk_percent', 0.02)
            result = PositionSizer.atr_based(capital, price, atr, risk_pct)
            return result

        elif method == 'kelly':
            win_rate = kwargs.get('win_rate', 0.5)
            avg_win = kwargs.get('avg_win', 100)
            avg_loss = kwargs.get('avg_loss', 100)
            fraction = kwargs.get('fraction', 0.25)

            percent = PositionSizer.kelly_criterion(
                capital, win_rate, avg_win, avg_loss, fraction
            )
            position_size = PositionSizer.fixed_percent(capital, percent, price)

        else:
            position_size = PositionSizer.fixed_percent(capital, 0.1, price)

        # Apply maximum position size limit
        max_quantity = (capital * self.max_position_size) / price
        position_size = min(position_size, max_quantity)

        # Calculate position value
        position_value = position_size * price

        return {
            'quantity': position_size,
            'position_value': position_value,
            'position_percent': position_value / capital,
            'stop_loss': stop_loss
        }

    def check_risk_limits(
        self,
        capital: float,
        proposed_position: float,
        correlation_group: str = 'default'
    ) -> tuple[bool, str]:
        """
        Check if proposed trade passes risk limits.

        Args:
            capital: Total capital
            proposed_position: Proposed position value
            correlation_group: Group identifier for correlation

        Returns:
            Tuple of (allowed, reason)
        """
        position_percent = proposed_position / capital

        # Check max position size
        if position_percent > self.max_position_size:
            return False, f"Position size {position_percent*100:.1f}% exceeds max {self.max_position_size*100:.1f}%"

        # Check portfolio risk
        total_risk = sum(
            pos['value'] for pos in self.open_positions
            if pos['group'] == correlation_group
        )
        total_risk += proposed_position

        if total_risk / capital > self.max_portfolio_risk:
            return False, f"Portfolio risk would exceed {self.max_portfolio_risk*100:.1f}%"

        # Check daily loss limit
        if abs(self.daily_pnl) / capital > self.max_daily_loss:
            return False, f"Daily loss limit of {self.max_daily_loss*100:.1f}% reached"

        return True, "OK"

    def add_position(self, position: Dict) -> None:
        """Track an open position"""
        self.open_positions.append(position)

    def remove_position(self, position_id: str) -> None:
        """Remove a closed position"""
        self.open_positions = [
            p for p in self.open_positions if p.get('id') != position_id
        ]

    def update_daily_pnl(self, pnl: float) -> None:
        """Update daily PnL tracking"""
        self.daily_pnl += pnl

    def reset_daily(self) -> None:
        """Reset daily tracking (call at start of new day)"""
        self.daily_pnl = 0.0
        self.daily_trades = []


# Convenience function
def calculate_position_size(
    capital: float,
    price: float,
    stop_loss: float,
    risk_percent: float = 0.02,
    method: str = 'atr'
) -> Dict[str, float]:
    """
    Convenience function for position sizing.

    Args:
        capital: Trading capital
        price: Entry price
        stop_loss: Stop loss price
        risk_percent: Percentage of capital to risk
        method: Sizing method

    Returns:
        Position details dict
    """
    risk_amount = capital * risk_percent
    stop_distance = abs(price - stop_loss)

    if stop_distance == 0:
        return {'quantity': 0, 'position_value': 0}

    quantity = risk_amount / stop_distance
    position_value = quantity * price

    return {
        'quantity': quantity,
        'position_value': position_value,
        'stop_loss': stop_loss,
        'risk_amount': risk_amount,
        'risk_percent': risk_percent
    }
