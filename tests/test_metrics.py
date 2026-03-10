"""
Test Suite for Metrics Module
==============================

Unit tests for trading and prediction metrics.

Run with:
    pytest tests/test_metrics.py -v

Author: [Your Name]
Date: 2025
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.metrics import TradingMetrics, PredictionMetrics


class TestTradingMetrics:
    """Tests for TradingMetrics class."""
    
    def test_sharpe_ratio_positive(self):
        """Test Sharpe ratio with positive returns."""
        # Daily returns: consistently positive
        returns = np.array([0.01, 0.02, 0.015, 0.01, 0.02])
        
        sharpe = TradingMetrics.sharpe_ratio(returns)
        
        assert sharpe > 0  # Positive returns should give positive Sharpe
    
    def test_sharpe_ratio_negative(self):
        """Test Sharpe ratio with negative returns."""
        returns = np.array([-0.01, -0.02, -0.015, -0.01, -0.02])
        
        sharpe = TradingMetrics.sharpe_ratio(returns)
        
        assert sharpe < 0  # Negative returns should give negative Sharpe
    
    def test_sharpe_ratio_zero_std(self):
        """Test Sharpe ratio with zero standard deviation."""
        returns = np.array([0.01, 0.01, 0.01, 0.01])
        
        sharpe = TradingMetrics.sharpe_ratio(returns)
        
        # Should handle zero std gracefully
        assert not np.isnan(sharpe)
        assert not np.isinf(sharpe)
    
    def test_sortino_ratio(self):
        """Test Sortino ratio calculation."""
        # Mix of positive and negative returns
        returns = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
        
        sortino = TradingMetrics.sortino_ratio(returns)
        
        # Should return a valid number
        assert not np.isnan(sortino)
    
    def test_max_drawdown(self):
        """Test maximum drawdown calculation."""
        # Portfolio value series with a drawdown
        values = np.array([100, 110, 105, 95, 90, 100, 110])
        
        max_dd = TradingMetrics.max_drawdown(values)
        
        # Max drawdown should be when we went from 110 to 90 = 18.18%
        assert abs(max_dd - 0.1818) < 0.01
    
    def test_max_drawdown_no_drawdown(self):
        """Test max drawdown with no drawdown."""
        values = np.array([100, 110, 120, 130, 140])
        
        max_dd = TradingMetrics.max_drawdown(values)
        
        assert max_dd == 0
    
    def test_win_rate(self):
        """Test win rate calculation."""
        # 3 wins out of 5 trades
        trade_returns = np.array([0.05, -0.02, 0.03, 0.01, -0.01])
        
        win_rate = TradingMetrics.win_rate(trade_returns)
        
        assert win_rate == 0.6  # 60% win rate
    
    def test_win_rate_all_wins(self):
        """Test win rate with all winning trades."""
        trade_returns = np.array([0.01, 0.02, 0.03])
        
        win_rate = TradingMetrics.win_rate(trade_returns)
        
        assert win_rate == 1.0
    
    def test_win_rate_all_losses(self):
        """Test win rate with all losing trades."""
        trade_returns = np.array([-0.01, -0.02, -0.03])
        
        win_rate = TradingMetrics.win_rate(trade_returns)
        
        assert win_rate == 0.0
    
    def test_calmar_ratio(self):
        """Test Calmar ratio calculation."""
        returns = np.array([0.01, 0.02, -0.01, 0.015, 0.01])
        values = np.array([100, 102, 104, 103, 105, 106])
        
        calmar = TradingMetrics.calmar_ratio(returns, values)
        
        assert not np.isnan(calmar)
    
    def test_profit_factor(self):
        """Test profit factor calculation."""
        # Gross profit = 0.05 + 0.03 = 0.08
        # Gross loss = 0.02 + 0.01 = 0.03
        trade_returns = np.array([0.05, -0.02, 0.03, -0.01])
        
        pf = TradingMetrics.profit_factor(trade_returns)
        
        expected = 0.08 / 0.03
        assert abs(pf - expected) < 0.01
    
    def test_compute_all_metrics(self):
        """Test computing all metrics at once."""
        returns = np.array([0.01, -0.005, 0.02, 0.015, -0.01, 0.01])
        values = np.array([100, 101, 100.5, 102.5, 104, 103, 104])
        trade_returns = np.array([0.03, -0.01, 0.02])
        
        metrics = TradingMetrics.compute_all(returns, values, trade_returns)
        
        assert 'sharpe_ratio' in metrics
        assert 'sortino_ratio' in metrics
        assert 'max_drawdown' in metrics
        assert 'win_rate' in metrics
        assert 'calmar_ratio' in metrics
        assert 'profit_factor' in metrics


class TestPredictionMetrics:
    """Tests for PredictionMetrics class."""
    
    def test_mse(self):
        """Test Mean Squared Error."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.2, 2.9, 4.1])
        
        mse = PredictionMetrics.mse(y_true, y_pred)
        
        # MSE = mean((0.1^2 + 0.2^2 + 0.1^2 + 0.1^2)) = 0.0175
        assert abs(mse - 0.0175) < 0.001
    
    def test_rmse(self):
        """Test Root Mean Squared Error."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0])  # Perfect prediction
        
        rmse = PredictionMetrics.rmse(y_true, y_pred)
        
        assert rmse == 0.0
    
    def test_mae(self):
        """Test Mean Absolute Error."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 3.1, 4.1])
        
        mae = PredictionMetrics.mae(y_true, y_pred)
        
        assert abs(mae - 0.1) < 0.001
    
    def test_mape(self):
        """Test Mean Absolute Percentage Error."""
        y_true = np.array([100.0, 200.0, 300.0, 400.0])
        y_pred = np.array([110.0, 190.0, 315.0, 380.0])
        
        mape = PredictionMetrics.mape(y_true, y_pred)
        
        # MAPE should be around 5%
        assert 0 < mape < 10
    
    def test_mape_zero_handling(self):
        """Test MAPE handles zeros gracefully."""
        y_true = np.array([0.0, 100.0, 200.0])
        y_pred = np.array([10.0, 110.0, 190.0])
        
        mape = PredictionMetrics.mape(y_true, y_pred)
        
        # Should not raise error or return inf
        assert not np.isinf(mape)
    
    def test_r2_perfect(self):
        """Test R-squared with perfect prediction."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        r2 = PredictionMetrics.r2(y_true, y_pred)
        
        assert abs(r2 - 1.0) < 0.001
    
    def test_r2_good(self):
        """Test R-squared with good prediction."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.0, 5.1])
        
        r2 = PredictionMetrics.r2(y_true, y_pred)
        
        assert r2 > 0.9  # Should be high for close predictions
    
    def test_directional_accuracy(self):
        """Test directional accuracy calculation."""
        y_true = np.array([1.0, 2.0, 1.5, 2.5, 2.0])  # Up, Down, Up, Down
        y_pred = np.array([1.0, 2.2, 1.4, 2.6, 1.8])  # Should match all directions
        
        da = PredictionMetrics.directional_accuracy(y_true, y_pred)
        
        assert da == 1.0  # Perfect directional accuracy
    
    def test_compute_all_predictions(self):
        """Test computing all prediction metrics."""
        y_true = np.array([100, 110, 105, 115, 120])
        y_pred = np.array([98, 112, 104, 118, 119])
        
        metrics = PredictionMetrics.compute_all(y_true, y_pred)
        
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'mape' in metrics
        assert 'r2' in metrics
        assert 'directional_accuracy' in metrics


class TestEdgeCases:
    """Tests for edge cases in metrics."""
    
    def test_empty_array_handling(self):
        """Test handling of empty arrays."""
        empty = np.array([])
        
        # These should not raise exceptions
        with pytest.raises((ValueError, ZeroDivisionError, IndexError)):
            TradingMetrics.sharpe_ratio(empty)
    
    def test_single_value(self):
        """Test handling of single value arrays."""
        single = np.array([0.01])
        
        # Should handle gracefully
        sharpe = TradingMetrics.sharpe_ratio(single)
        assert not np.isnan(sharpe) or sharpe == 0
    
    def test_constant_values(self):
        """Test handling of constant values."""
        constant = np.array([100, 100, 100, 100, 100])
        
        max_dd = TradingMetrics.max_drawdown(constant)
        
        assert max_dd == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
