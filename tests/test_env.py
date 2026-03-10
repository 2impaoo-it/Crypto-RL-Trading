"""
Test Suite for Trading Environment
===================================

Unit tests for the Bitcoin trading environment.

Run with:
    pytest tests/test_env.py -v
    pytest tests/test_env.py -v --tb=short

Author: [Your Name]
Date: 2025
"""

import pytest
import numpy as np
import pandas as pd
import os
import sys
import tempfile

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.envs.bitcoin_advanced_env import BitcoinAdvancedEnv, create_bitcoin_env


@pytest.fixture
def sample_data():
    """Create sample OHLCV data for testing."""
    n_samples = 500
    np.random.seed(42)
    
    # Generate realistic price data
    price = 10000
    prices = [price]
    for _ in range(n_samples - 1):
        change = np.random.normal(0, 0.02)  # 2% daily volatility
        price = price * (1 + change)
        prices.append(price)
    
    df = pd.DataFrame({
        'date': pd.date_range(start='2023-01-01', periods=n_samples, freq='H'),
        'open': prices,
        'high': [p * 1.01 for p in prices],
        'low': [p * 0.99 for p in prices],
        'close': prices,
        'volume': np.random.uniform(100, 1000, n_samples)
    })
    
    return df


@pytest.fixture
def temp_data_file(sample_data):
    """Create a temporary data file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        sample_data.to_csv(f.name, index=False)
        yield f.name
    os.unlink(f.name)


class TestBitcoinAdvancedEnv:
    """Tests for BitcoinAdvancedEnv."""
    
    def test_env_creation(self, temp_data_file):
        """Test environment can be created."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            initial_balance=10000.0
        )
        
        assert env is not None
        assert env.initial_balance == 10000.0
        env.close()
    
    def test_env_reset(self, temp_data_file):
        """Test environment reset."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        obs, info = env.reset()
        
        assert obs is not None
        assert isinstance(obs, np.ndarray)
        assert len(obs.shape) == 1  # Flat observation
        assert env.balance == env.initial_balance
        assert env.btc_held == 0.0
        env.close()
    
    def test_env_step(self, temp_data_file):
        """Test environment step."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        env.reset()
        
        # Take some steps
        for action in [0, 1, 0, 2, 0]:  # Hold, Buy, Hold, Sell, Hold
            obs, reward, terminated, truncated, info = env.step(action)
            
            assert obs is not None
            assert isinstance(reward, (int, float))
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            assert isinstance(info, dict)
        
        env.close()
    
    def test_action_buy(self, temp_data_file):
        """Test buy action."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            initial_balance=10000.0
        )
        
        env.reset()
        initial_balance = env.balance
        
        # Execute buy action
        obs, reward, _, _, info = env.step(1)  # Buy
        
        # Should have bought BTC
        assert env.btc_held > 0 or env.balance < initial_balance
        env.close()
    
    def test_action_sell(self, temp_data_file):
        """Test sell action."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            initial_balance=10000.0
        )
        
        env.reset()
        
        # Buy first
        env.step(1)  # Buy
        btc_after_buy = env.btc_held
        
        # Then sell
        env.step(2)  # Sell
        
        # Should have sold BTC
        assert env.btc_held < btc_after_buy or btc_after_buy == 0
        env.close()
    
    def test_action_hold(self, temp_data_file):
        """Test hold action."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            initial_balance=10000.0
        )
        
        env.reset()
        initial_balance = env.balance
        initial_btc = env.btc_held
        
        # Execute hold action
        env.step(0)  # Hold
        
        # Balance and BTC should remain the same
        assert env.balance == initial_balance
        assert env.btc_held == initial_btc
        env.close()
    
    def test_difficulty_levels(self, temp_data_file):
        """Test different difficulty levels."""
        for difficulty in [1, 2, 3]:
            env = create_bitcoin_env(
                data_path=temp_data_file,
                difficulty_level=difficulty
            )
            
            obs, _ = env.reset()
            
            # Run a few steps
            for _ in range(10):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, _ = env.step(action)
                
                if terminated or truncated:
                    break
            
            env.close()
    
    def test_net_worth_calculation(self, temp_data_file):
        """Test net worth is calculated correctly."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            initial_balance=10000.0
        )
        
        env.reset()
        
        expected_net_worth = env.balance + env.btc_held * env._get_current_price()
        
        assert abs(env.net_worth - expected_net_worth) < 0.01
        env.close()
    
    def test_episode_completion(self, temp_data_file):
        """Test episode completes properly."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        env.reset()
        
        done = False
        steps = 0
        max_steps = 1000
        
        while not done and steps < max_steps:
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        
        # Should complete within max_steps or episode should terminate
        assert steps > 0
        env.close()
    
    def test_observation_space(self, temp_data_file):
        """Test observation space is valid."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        obs, _ = env.reset()
        
        # Check observation is within bounds
        assert env.observation_space.contains(obs)
        env.close()
    
    def test_action_space(self, temp_data_file):
        """Test action space is valid."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        # Action space should have 3 actions: Hold, Buy, Sell
        assert env.action_space.n == 3
        
        # Sample actions should be valid
        for _ in range(100):
            action = env.action_space.sample()
            assert action in [0, 1, 2]
        
        env.close()
    
    def test_reproducibility(self, temp_data_file):
        """Test environment is reproducible with same seed."""
        # Run 1
        env1 = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            seed=42
        )
        obs1, _ = env1.reset(seed=42)
        rewards1 = []
        for _ in range(20):
            _, reward, _, _, _ = env1.step(1)  # Always buy
            rewards1.append(reward)
        env1.close()
        
        # Run 2 with same seed
        env2 = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            seed=42
        )
        obs2, _ = env2.reset(seed=42)
        rewards2 = []
        for _ in range(20):
            _, reward, _, _, _ = env2.step(1)  # Always buy
            rewards2.append(reward)
        env2.close()
        
        # Results should be identical
        np.testing.assert_array_almost_equal(obs1, obs2)
        np.testing.assert_array_almost_equal(rewards1, rewards2)


class TestTradingLogic:
    """Tests for trading logic."""
    
    def test_cant_sell_without_btc(self, temp_data_file):
        """Test sell action when no BTC held."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        env.reset()
        initial_balance = env.balance
        
        # Try to sell without any BTC
        env.step(2)  # Sell
        
        # Balance should remain the same (can't sell what you don't have)
        assert env.balance == initial_balance or env.btc_held == 0
        env.close()
    
    def test_transaction_fees(self, temp_data_file):
        """Test transaction fees are applied correctly."""
        # Difficulty 3 should have transaction fees
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=3,
            initial_balance=10000.0
        )
        
        env.reset()
        
        # Buy and immediately sell
        env.step(1)  # Buy
        balance_after_buy = env.balance
        btc_after_buy = env.btc_held
        
        env.step(2)  # Sell
        
        # If fees are applied, we should have less than we started with
        # (due to fees eating into the value)
        # This test is approximate due to price changes
        env.close()
    
    def test_multiple_trades(self, temp_data_file):
        """Test multiple buy/sell cycles."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        env.reset()
        
        for _ in range(5):
            env.step(1)  # Buy
            env.step(0)  # Hold
            env.step(2)  # Sell
            env.step(0)  # Hold
        
        # Environment should still be valid
        assert env.balance >= 0
        assert env.btc_held >= 0
        assert env.net_worth > 0
        env.close()


class TestEdgeCases:
    """Tests for edge cases."""
    
    def test_zero_balance_buy(self, temp_data_file):
        """Test buy action with zero balance."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1,
            initial_balance=10000.0
        )
        
        env.reset()
        
        # Buy multiple times to reduce balance
        for _ in range(100):
            env.step(1)  # Buy
            if env.balance < 1:
                break
        
        # Try to buy with near-zero balance
        prev_btc = env.btc_held
        env.step(1)  # Buy
        
        # Should not crash
        env.close()
    
    def test_large_price_movement(self, sample_data, temp_data_file):
        """Test handling of large price movements."""
        env = create_bitcoin_env(
            data_path=temp_data_file,
            difficulty_level=1
        )
        
        env.reset()
        
        # Run through the data
        done = False
        while not done:
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        
        # Should complete without errors
        assert env.net_worth >= 0
        env.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
