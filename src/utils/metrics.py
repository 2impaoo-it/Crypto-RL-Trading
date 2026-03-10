"""
Metrics Module
==============

Evaluation metrics for trading systems and prediction models.

Trading Metrics:
    - Sharpe Ratio (risk-adjusted returns)
    - Maximum Drawdown (largest peak-to-trough decline)
    - Win Rate (percentage of profitable trades)
    - Sortino Ratio (downside risk-adjusted)
    - Calmar Ratio (return/max drawdown)

Prediction Metrics:
    - MAE, MSE, RMSE
    - MAPE (Mean Absolute Percentage Error)
    - R² Score

Author: [NgocBao]
Date: 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 365
) -> float:
    """
    Calculate annualized Sharpe Ratio.
    
    Formula:
        Sharpe = (mean_return - risk_free) / std_return * sqrt(periods)
    
    Args:
        returns: Array of returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of periods per year (365 for daily)
    
    Returns:
        Sharpe ratio
    """
    if len(returns) < 2:
        return 0.0
    
    excess_returns = returns - (risk_free_rate / periods_per_year)
    std = np.std(excess_returns)
    
    if std < 1e-10:
        return 0.0
    
    return float(np.mean(excess_returns) / std * np.sqrt(periods_per_year))


def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
    """
    Calculate Maximum Drawdown.
    
    Formula:
        MDD = max((peak - trough) / peak)
    
    Args:
        portfolio_values: Array of portfolio values over time
    
    Returns:
        Maximum drawdown as percentage (0-100)
    """
    if len(portfolio_values) < 2:
        return 0.0
    
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (peak - portfolio_values) / peak
    
    return float(np.max(drawdown) * 100)


def calculate_win_rate(trades: List[Dict]) -> float:
    """
    Calculate trade win rate.
    
    Args:
        trades: List of trade dictionaries with 'profit' key
    
    Returns:
        Win rate as percentage
    """
    if not trades:
        return 0.0
    
    profitable = sum(1 for t in trades if t.get('profit', 0) > 0)
    return (profitable / len(trades)) * 100


def calculate_sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 365
) -> float:
    """
    Calculate Sortino Ratio (uses downside deviation only).
    
    Args:
        returns: Array of returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Trading periods per year
    
    Returns:
        Sortino ratio
    """
    if len(returns) < 2:
        return 0.0
    
    excess_returns = returns - (risk_free_rate / periods_per_year)
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0:
        return float('inf') if np.mean(excess_returns) > 0 else 0.0
    
    downside_std = np.sqrt(np.mean(downside_returns ** 2))
    
    if downside_std < 1e-10:
        return 0.0
    
    return float(np.mean(excess_returns) / downside_std * np.sqrt(periods_per_year))


def calculate_calmar_ratio(
    total_return: float,
    max_drawdown: float
) -> float:
    """
    Calculate Calmar Ratio (return / max drawdown).
    
    Args:
        total_return: Total return as percentage
        max_drawdown: Maximum drawdown as percentage
    
    Returns:
        Calmar ratio
    """
    if max_drawdown < 1e-10:
        return 0.0
    
    return total_return / max_drawdown


def calculate_trading_metrics(
    portfolio_values: np.ndarray,
    trades: Optional[List[Dict]] = None,
    initial_balance: float = 10000.0
) -> Dict[str, float]:
    """
    Calculate comprehensive trading metrics.
    
    Args:
        portfolio_values: Array of portfolio values
        trades: List of trade records
        initial_balance: Starting capital
    
    Returns:
        Dictionary of all trading metrics
    """
    if len(portfolio_values) < 2:
        return {}
    
    # Calculate returns
    returns = np.diff(portfolio_values) / portfolio_values[:-1]
    
    # Total return
    total_return = ((portfolio_values[-1] - initial_balance) / initial_balance) * 100
    
    # Risk metrics
    sharpe = calculate_sharpe_ratio(returns)
    max_dd = calculate_max_drawdown(portfolio_values)
    sortino = calculate_sortino_ratio(returns)
    calmar = calculate_calmar_ratio(total_return, max_dd)
    
    # Trade metrics
    win_rate = calculate_win_rate(trades) if trades else 0.0
    num_trades = len(trades) if trades else 0
    
    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'sortino_ratio': sortino,
        'calmar_ratio': calmar,
        'win_rate': win_rate,
        'num_trades': num_trades,
        'final_value': float(portfolio_values[-1]),
        'volatility': float(np.std(returns) * np.sqrt(365) * 100)
    }


def calculate_prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate prediction accuracy metrics.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
    
    Returns:
        Dictionary with MAE, MSE, RMSE, MAPE, R²
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    # MAPE (avoid division by zero)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    r2 = r2_score(y_true, y_pred)
    
    return {
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse),
        'MAPE': float(mape),
        'R2': float(r2)
    }


def print_metrics_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: Optional[List[str]] = None
):
    """
    Print formatted comparison table of metrics.
    
    Args:
        results: Dict of {model_name: metrics_dict}
        metrics: List of metrics to display (default: all)
    """
    if not results:
        print("No results to display")
        return
    
    # Get all metrics if not specified
    if metrics is None:
        metrics = list(list(results.values())[0].keys())
    
    # Header
    models = list(results.keys())
    header = f"{'Metric':<20}" + "".join(f"{m:<15}" for m in models)
    print("=" * len(header))
    print(header)
    print("=" * len(header))
    
    # Rows
    for metric in metrics:
        row = f"{metric:<20}"
        for model in models:
            value = results[model].get(metric, 'N/A')
            if isinstance(value, float):
                row += f"{value:<15.4f}"
            else:
                row += f"{str(value):<15}"
        print(row)
    
    print("=" * len(header))


if __name__ == "__main__":
    print("Testing Metrics Module...")
    
    # Create sample portfolio
    np.random.seed(42)
    portfolio = 10000 * (1 + np.cumsum(np.random.randn(100) * 0.02))
    
    # Create sample trades
    trades = [
        {'profit': 100},
        {'profit': -50},
        {'profit': 200},
        {'profit': -30},
        {'profit': 150}
    ]
    
    # Calculate trading metrics
    metrics = calculate_trading_metrics(portfolio, trades, 10000)
    print("\nTrading Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test prediction metrics
    y_true = np.array([100, 102, 105, 103, 108])
    y_pred = np.array([99, 103, 104, 104, 107])
    
    pred_metrics = calculate_prediction_metrics(y_true, y_pred)
    print("\nPrediction Metrics:")
    for k, v in pred_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nTest passed!")
