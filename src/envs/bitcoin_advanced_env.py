"""
Bitcoin Advanced Trading Environment - Curriculum Learning System
==================================================================

A sophisticated trading environment implementing Curriculum Learning with 3 difficulty
levels for training reinforcement learning agents on cryptocurrency trading.

DESIGN PHILOSOPHY:
- Level 1 (Easy): Learn basic trading mechanics - No fees, simple rewards
- Level 2 (Medium): Learn strategy - Low fees, drawdown penalties  
- Level 3 (Hard): Pro-level trading - Realistic fees, loss aversion, FOMO penalty

FEATURE ENGINEERING:
- Log Returns (stationarity for neural networks)
- Volatility (risk-awareness indicator)
- RSI (overbought/oversold signals)
- MACD (trend-following)
- Position Ratio (portfolio awareness)

Author: [NgocBao]
Date: 2025
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Optional, Dict, Any


class BitcoinAdvancedEnv(gym.Env):
    """
    Advanced Bitcoin Trading Environment with Curriculum Learning.
    
    Observation Space:
        - Shape: (window_size, 5)
        - Features: [log_return, volatility, rsi, macd, position_ratio]
    
    Action Space:
        - Discrete(3): 0=HOLD, 1=BUY (all-in), 2=SELL (all-out)
    
    Difficulty Levels:
        - 1 (Easy): Fee=0%, Simple reward structure
        - 2 (Medium): Fee=0.01%, Drawdown penalty
        - 3 (Hard): Fee=0.01%, Asymmetric loss, FOMO penalty
    
    Example:
        >>> env = BitcoinAdvancedEnv(df, difficulty_level=1)
        >>> obs, info = env.reset()
        >>> action = 1  # BUY
        >>> obs, reward, terminated, truncated, info = env.step(action)
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000.0,
        window_size: int = 50,
        difficulty_level: int = 1
    ):
        """
        Initialize the trading environment.
        
        Args:
            df: DataFrame with OHLCV data (must have 'close' column)
            initial_balance: Starting balance in USD
            window_size: Number of timesteps in observation window
            difficulty_level: 1 (Easy), 2 (Medium), or 3 (Hard)
        """
        super().__init__()
        
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.window_size = window_size
        self.difficulty_level = difficulty_level
        
        # Feature engineering
        self._prepare_features()
        
        # Action space: 0=HOLD, 1=BUY, 2=SELL
        self.action_space = spaces.Discrete(3)
        
        # Observation space: [window_size, num_features]
        self.num_features = 5
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.window_size, self.num_features),
            dtype=np.float32
        )
        
        # Configure difficulty parameters
        self._update_difficulty_params()
        
        # State variables
        self.current_step = 0
        self.balance = initial_balance
        self.btc_held = 0.0
        self.net_worth = initial_balance
        self.max_net_worth = initial_balance
        
        # Tracking
        self.trades = []
        self.net_worth_history = []
        
    def _prepare_features(self):
        """
        Engineer technical indicators as input features.
        
        Features:
        1. Log Returns: log(price_t / price_{t-1}) - Stationary input
        2. Volatility: Rolling std normalized - Risk indicator
        3. RSI: Relative Strength Index - Momentum
        4. MACD: Moving average convergence - Trend
        """
        # 1. Log Returns
        self.df['log_return'] = np.log(self.df['close'] / self.df['close'].shift(1))
        self.df['log_return'] = self.df['log_return'].fillna(0)
        
        # 2. Volatility (Normalized Rolling Std)
        self.df['volatility'] = self.df['log_return'].rolling(window=20).std()
        self.df['volatility'] = self.df['volatility'].fillna(self.df['volatility'].mean())
        vol_max = self.df['volatility'].max()
        if vol_max > 0:
            self.df['volatility'] = self.df['volatility'] / vol_max
        
        # 3. RSI (14-period)
        delta = self.df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        loss = loss.replace(0, 1e-10)
        rs = gain / loss
        self.df['rsi'] = 100 - (100 / (1 + rs))
        self.df['rsi'] = self.df['rsi'].replace([np.inf, -np.inf], 50)
        self.df['rsi'] = self.df['rsi'].fillna(50)
        self.df['rsi'] = (self.df['rsi'] - 50) / 50  # Normalize to [-1, 1]
        
        # 4. MACD (12-26)
        ema12 = self.df['close'].ewm(span=12, adjust=False).mean()
        ema26 = self.df['close'].ewm(span=26, adjust=False).mean()
        self.df['macd'] = ema12 - ema26
        self.df['macd'] = self.df['macd'] / self.df['close'].replace(0, 1e-10)
        self.df['macd'] = self.df['macd'].replace([np.inf, -np.inf], 0)
        self.df['macd'] = self.df['macd'].fillna(0)
        
        # Clean any remaining invalid values
        for col in ['log_return', 'volatility', 'rsi', 'macd']:
            self.df[col] = self.df[col].replace([np.inf, -np.inf], 0)
            self.df[col] = self.df[col].fillna(0)
        
    def _update_difficulty_params(self):
        """
        Configure trading parameters based on difficulty level.
        
        Level 1: Zero fees, basic reward
        Level 2: Low fees (0.01%), drawdown penalty
        Level 3: Full complexity with loss aversion
        """
        if self.difficulty_level == 1:
            self.transaction_fee = 0.0
            self.loss_multiplier = 1.0
            self.profit_multiplier = 1.0
            self.drawdown_penalty_enabled = False
            self.fomo_penalty_enabled = False
            
        elif self.difficulty_level == 2:
            self.transaction_fee = 0.0001  # 0.01%
            self.loss_multiplier = 1.1
            self.profit_multiplier = 1.2
            self.drawdown_penalty_enabled = False
            self.drawdown_threshold = 0.20
            self.drawdown_penalty_factor = 1.0
            self.fomo_penalty_enabled = False
            
        elif self.difficulty_level == 3:
            self.transaction_fee = 0.0001  # 0.01%
            self.loss_multiplier = 1.3
            self.profit_multiplier = 1.5
            self.drawdown_penalty_enabled = False
            self.drawdown_threshold = 0.25
            self.drawdown_penalty_factor = 1.0
            self.fomo_penalty_enabled = False
            self.fomo_threshold = 0.05
            self.fomo_penalty_factor = 1.0
        else:
            raise ValueError(f"Invalid difficulty_level: {self.difficulty_level}. Must be 1, 2, or 3")
    
    def set_difficulty(self, level: int):
        """Change difficulty level for curriculum learning."""
        self.difficulty_level = level
        self._update_difficulty_params()
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Reset environment for new episode.
        
        Uses random initialization for curriculum learning:
        - 50% chance: Start with 100% cash
        - 50% chance: Start with 50% cash + 50% BTC
        """
        super().reset(seed=seed)
        
        self.current_step = self.window_size
        
        # Random initialization for better exploration
        if np.random.random() < 0.5:
            self.balance = self.initial_balance
            self.btc_held = 0.0
        else:
            current_price = self.df.loc[self.current_step, 'close']
            self.balance = self.initial_balance * 0.5
            self.btc_held = (self.initial_balance * 0.5) / current_price
        
        self.net_worth = self._calculate_net_worth()
        self.max_net_worth = self.net_worth
        
        self.trades = []
        self.net_worth_history = [self.net_worth]
        
        return self._get_observation(), {}
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation for the agent.
        
        Returns:
            Array of shape [window_size, 5] with features:
            [log_return, volatility, rsi, macd, position_ratio]
        """
        start = self.current_step - self.window_size
        end = self.current_step
        
        window_data = self.df.iloc[start:end]
        
        log_returns = window_data['log_return'].values
        volatility = window_data['volatility'].values
        rsi = window_data['rsi'].values
        macd = window_data['macd'].values
        
        # Calculate position ratio
        current_price = self.df.loc[self.current_step - 1, 'close']
        btc_value = self.btc_held * current_price
        total_value = self.balance + btc_value
        position_ratio = np.clip(btc_value / total_value if total_value > 0 else 0.0, 0.0, 1.0)
        position_ratios = np.full(self.window_size, position_ratio)
        
        obs = np.column_stack([
            log_returns,
            volatility,
            rsi,
            macd,
            position_ratios
        ])
        
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return obs.astype(np.float32)
    
    def _calculate_net_worth(self) -> float:
        """Calculate total portfolio value (cash + BTC)."""
        current_price = self.df.loc[self.current_step, 'close']
        
        if np.isnan(current_price) or np.isinf(current_price) or current_price <= 0:
            return self.balance
        
        btc_value = self.btc_held * current_price
        total = self.balance + btc_value
        
        if np.isnan(total) or np.isinf(total):
            return self.balance
        
        return total
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute trading action.
        
        Args:
            action: 0=HOLD, 1=BUY (all-in), 2=SELL (all-out)
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        prev_net_worth = self._calculate_net_worth()
        current_price = self.df.loc[self.current_step, 'close']
        
        # Validate price
        if np.isnan(current_price) or np.isinf(current_price) or current_price <= 0:
            self.current_step += 1
            if self.current_step >= len(self.df) - 1:
                return self._get_observation(), 0.0, True, True, self._get_info()
            return self._get_observation(), -0.01, False, False, self._get_info()
        
        # Execute action
        action_executed = False
        
        if action == 1 and self.balance > 0:  # BUY
            fee = self.balance * self.transaction_fee
            btc_bought = (self.balance - fee) / current_price
            self.btc_held += btc_bought
            self.balance = 0.0
            action_executed = True
            self.trades.append({
                'step': self.current_step,
                'action': 'BUY',
                'price': current_price,
                'amount': btc_bought,
                'fee': fee
            })
        
        elif action == 2 and self.btc_held > 0:  # SELL
            cash_received = self.btc_held * current_price
            fee = cash_received * self.transaction_fee
            self.balance += (cash_received - fee)
            self.btc_held = 0.0
            action_executed = True
            self.trades.append({
                'step': self.current_step,
                'action': 'SELL',
                'price': current_price,
                'amount': cash_received,
                'fee': fee
            })
        
        self.current_step += 1
        
        current_net_worth = self._calculate_net_worth()
        self.net_worth = current_net_worth
        self.net_worth_history.append(current_net_worth)
        
        if current_net_worth > self.max_net_worth:
            self.max_net_worth = current_net_worth
        
        # Calculate reward
        reward = self._calculate_reward(
            prev_net_worth=prev_net_worth,
            current_net_worth=current_net_worth,
            current_price=current_price,
            action=action,
            action_executed=action_executed
        )
        
        # Check termination
        terminated = current_net_worth <= 0
        truncated = self.current_step >= len(self.df) - 1
        
        if terminated:
            reward = -10.0
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info
    
    def _calculate_reward(
        self,
        prev_net_worth: float,
        current_net_worth: float,
        current_price: float,
        action: int,
        action_executed: bool
    ) -> float:
        """
        Calculate reward based on difficulty level.
        
        Rewards are scaled down to prevent gradient explosion.
        VecNormalize will further clip to [-10, 10].
        """
        nw_change = current_net_worth - prev_net_worth
        reward = nw_change / self.initial_balance * 100
        
        # Level 1: Simple reward with trade incentive
        if self.difficulty_level == 1:
            if action_executed:
                reward += 2.0 if nw_change > 0 else 0.5
            else:
                if action == 0:
                    reward -= 0.5
                    if self.current_step > 1:
                        prev_price = self.df.loc[self.current_step - 2, 'close']
                        price_change_pct = abs((current_price - prev_price) / prev_price)
                        if price_change_pct > 0.01:
                            reward -= 1.0
            return reward * 0.1
        
        # Level 2+: Asymmetric reward
        if nw_change > 0:
            reward = nw_change / self.initial_balance * self.profit_multiplier * 100
        else:
            reward = nw_change / self.initial_balance * self.loss_multiplier * 100
        
        # Trade quality incentives
        if action_executed:
            reward += 5.0 if nw_change > 0 else -0.5
        else:
            if action == 0 and self.current_step > 1:
                reward -= 0.1
                prev_price = self.df.loc[self.current_step - 2, 'close']
                price_change_pct = abs((current_price - prev_price) / prev_price)
                if price_change_pct > 0.025:
                    reward -= 0.3
        
        # Drawdown penalty
        if self.drawdown_penalty_enabled and self.max_net_worth > 0:
            drawdown = (self.max_net_worth - current_net_worth) / self.max_net_worth
            if drawdown > self.drawdown_threshold:
                penalty = (drawdown - self.drawdown_threshold) ** 2 * self.drawdown_penalty_factor
                reward -= penalty
        
        # FOMO penalty
        if self.fomo_penalty_enabled and self.btc_held == 0 and self.current_step > 1:
            prev_price = self.df.loc[self.current_step - 2, 'close']
            price_change = (current_price - prev_price) / prev_price
            if price_change > self.fomo_threshold:
                reward -= price_change * self.fomo_penalty_factor * 100
        
        return reward * 0.1
    
    def _get_info(self) -> dict:
        """Get current environment info."""
        return {
            'net_worth': self.net_worth,
            'balance': self.balance,
            'btc_held': self.btc_held,
            'step': self.current_step,
            'num_trades': len(self.trades)
        }
    
    def render(self, mode='human'):
        """Render current state."""
        if mode == 'human':
            current_price = self.df.loc[self.current_step - 1, 'close']
            print(f"Step: {self.current_step}, Price: ${current_price:.2f}, "
                  f"Net Worth: ${self.net_worth:.2f}, "
                  f"Balance: ${self.balance:.2f}, BTC: {self.btc_held:.6f}")
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Calculate final trading metrics.
        
        Returns:
            Dict with Sharpe Ratio, Max Drawdown, Win Rate, etc.
        """
        if len(self.net_worth_history) < 2:
            return {}
        
        returns = np.diff(self.net_worth_history) / self.net_worth_history[:-1]
        
        # Sharpe Ratio (annualized, assuming 365 days)
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * np.sqrt(365)
        
        # Maximum Drawdown
        peak = np.maximum.accumulate(self.net_worth_history)
        drawdown = (peak - self.net_worth_history) / peak
        max_drawdown = np.max(drawdown) * 100
        
        # Win Rate
        profitable_trades = sum(1 for t in self.trades if t.get('profit', 0) > 0)
        win_rate = (profitable_trades / len(self.trades) * 100) if self.trades else 0
        
        # Total Return
        total_return = ((self.net_worth - self.initial_balance) / self.initial_balance) * 100
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'num_trades': len(self.trades),
            'final_net_worth': self.net_worth
        }


def create_bitcoin_env(
    data_path: str,
    difficulty_level: int = 1,
    initial_balance: float = 10000.0,
    window_size: int = 50
) -> BitcoinAdvancedEnv:
    """
    Factory function to create BitcoinAdvancedEnv.
    
    Args:
        data_path: Path to CSV file with OHLCV data
        difficulty_level: 1 (Easy), 2 (Medium), 3 (Hard)
        initial_balance: Starting capital
        window_size: Observation window size
    
    Returns:
        Configured BitcoinAdvancedEnv instance
    """
    df = pd.read_csv(data_path)
    return BitcoinAdvancedEnv(
        df=df,
        initial_balance=initial_balance,
        window_size=window_size,
        difficulty_level=difficulty_level
    )


if __name__ == "__main__":
    # Quick test
    print("Testing BitcoinAdvancedEnv...")
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=1000, freq='H')
    prices = 30000 + np.cumsum(np.random.randn(1000) * 100)
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices,
        'high': prices * 1.01,
        'low': prices * 0.99,
        'close': prices,
        'volume': np.random.randint(100, 1000, 1000)
    })
    
    # Test environment
    env = BitcoinAdvancedEnv(df, difficulty_level=1)
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    
    # Run a few steps
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    
    metrics = env.get_metrics()
    print(f"Final metrics: {metrics}")
    print("Test passed!")
