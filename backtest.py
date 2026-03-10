"""
Backtesting Script
===================

Run historical backtests with detailed performance analysis.

Features:
    - Walk-forward validation
    - Multiple time periods
    - Transaction cost simulation
    - Comparison with baselines

Usage:
    python backtest.py --model checkpoints/phase3_final.zip
    python backtest.py --model checkpoints/phase3_final.zip --start 2022-01-01 --end 2023-01-01

Author: [Your Name]
Date: 2025
"""

import argparse
import os
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, List, Tuple

try:
    from sb3_contrib import RecurrentPPO
    USE_RECURRENT = True
except ImportError:
    from stable_baselines3 import PPO as RecurrentPPO
    USE_RECURRENT = False

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.envs.bitcoin_advanced_env import create_bitcoin_env


class Backtester:
    """
    Historical backtesting with detailed analysis.
    """
    
    def __init__(
        self,
        model_path: str,
        data_path: str,
        initial_balance: float = 10000.0,
        transaction_fee: float = 0.001,
        vecnorm_path: str = None
    ):
        self.model_path = model_path
        self.data_path = data_path
        self.initial_balance = initial_balance
        self.transaction_fee = transaction_fee
        self.vecnorm_path = vecnorm_path
        
        self.model = RecurrentPPO.load(model_path)
        self._load_data()
    
    def _load_data(self):
        """Load and prepare data."""
        self.df = pd.read_csv(self.data_path)
        
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'])
        elif 'timestamp' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['timestamp'])
        else:
            self.df['date'] = pd.date_range(
                start='2020-01-01',
                periods=len(self.df),
                freq='H'
            )
        
        self.df.set_index('date', inplace=True)
    
    def run_backtest(
        self,
        start_date: str = None,
        end_date: str = None
    ) -> Dict:
        """
        Run backtest on specified date range.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        
        Returns:
            Backtest results dictionary
        """
        # Filter data by date
        df = self.df.copy()
        if start_date:
            df = df[df.index >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df.index <= pd.to_datetime(end_date)]
        
        if len(df) < 100:
            raise ValueError(f"Not enough data points ({len(df)}). Need at least 100.")
        
        print(f"Backtesting period: {df.index[0]} to {df.index[-1]}")
        print(f"Data points: {len(df)}")
        
        # Save filtered data temporarily
        temp_path = 'data/_backtest_temp.csv'
        df.reset_index().to_csv(temp_path, index=False)
        
        # Create environment
        def make_env():
            return create_bitcoin_env(
                data_path=temp_path,
                difficulty_level=3,
                initial_balance=self.initial_balance,
                window_size=50
            )
        
        env = DummyVecEnv([make_env])
        
        if self.vecnorm_path and os.path.exists(self.vecnorm_path):
            env = VecNormalize.load(self.vecnorm_path, env)
            env.training = False
            env.norm_reward = False
        else:
            env = VecNormalize(env, training=False, norm_reward=False)
        
        # Run backtest
        obs = env.reset()
        done = False
        
        history = {
            'date': [],
            'net_worth': [],
            'btc_held': [],
            'balance': [],
            'price': [],
            'action': [],
            'reward': []
        }
        
        if USE_RECURRENT:
            lstm_states = None
            episode_starts = np.ones((1,), dtype=bool)
        
        step = 0
        while not done:
            if USE_RECURRENT:
                action, lstm_states = self.model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True
                )
                episode_starts = np.zeros((1,), dtype=bool)
            else:
                action, _ = self.model.predict(obs, deterministic=True)
            
            obs, reward, done, info = env.step(action)
            
            base_env = env.venv.envs[0].env
            
            history['date'].append(base_env.current_step)
            history['net_worth'].append(base_env.net_worth)
            history['btc_held'].append(base_env.btc_held)
            history['balance'].append(base_env.balance)
            history['price'].append(base_env._get_current_price())
            history['action'].append(action[0])
            history['reward'].append(reward[0])
            
            step += 1
        
        env.close()
        os.remove(temp_path)
        
        # Calculate metrics
        results = self._calculate_metrics(history, df)
        results['history'] = history
        
        return results
    
    def _calculate_metrics(self, history: Dict, df: pd.DataFrame) -> Dict:
        """Calculate backtest metrics."""
        net_worth = np.array(history['net_worth'])
        prices = np.array(history['price'])
        actions = np.array(history['action'])
        
        # Returns
        final_value = net_worth[-1]
        total_return = (final_value - self.initial_balance) / self.initial_balance
        
        # Calculate daily returns (approximate)
        daily_returns = np.diff(net_worth) / net_worth[:-1]
        
        # Sharpe Ratio (annualized, assuming hourly data)
        if len(daily_returns) > 0 and np.std(daily_returns) > 0:
            sharpe = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(8760)  # Hours in year
        else:
            sharpe = 0
        
        # Maximum Drawdown
        peak = np.maximum.accumulate(net_worth)
        drawdown = (peak - net_worth) / peak
        max_drawdown = np.max(drawdown)
        
        # Win Rate
        trades = []
        entry_price = None
        for i, act in enumerate(actions):
            if act == 1 and entry_price is None:  # Buy
                entry_price = prices[i]
            elif act == 2 and entry_price is not None:  # Sell
                trade_return = (prices[i] - entry_price) / entry_price
                trades.append(trade_return)
                entry_price = None
        
        winning_trades = sum(1 for t in trades if t > 0)
        total_trades = len(trades)
        win_rate = winning_trades / max(total_trades, 1)
        
        # Profit Factor
        gross_profit = sum(t for t in trades if t > 0)
        gross_loss = abs(sum(t for t in trades if t < 0))
        profit_factor = gross_profit / max(gross_loss, 1e-8)
        
        # Buy and Hold comparison
        buy_hold_return = (prices[-1] - prices[0]) / prices[0]
        
        # Action distribution
        action_counts = np.bincount(actions, minlength=3)
        
        return {
            'period': {
                'start': str(df.index[0]),
                'end': str(df.index[-1]),
                'days': (df.index[-1] - df.index[0]).days
            },
            'performance': {
                'total_return': float(total_return * 100),
                'final_net_worth': float(final_value),
                'sharpe_ratio': float(sharpe),
                'max_drawdown': float(max_drawdown * 100),
                'win_rate': float(win_rate * 100),
                'profit_factor': float(profit_factor)
            },
            'trading': {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'avg_trade_return': float(np.mean(trades) * 100) if trades else 0,
                'hold_pct': float(action_counts[0] / len(actions) * 100),
                'buy_pct': float(action_counts[1] / len(actions) * 100),
                'sell_pct': float(action_counts[2] / len(actions) * 100)
            },
            'comparison': {
                'buy_hold_return': float(buy_hold_return * 100),
                'excess_return': float((total_return - buy_hold_return) * 100)
            }
        }
    
    def walk_forward_test(
        self,
        train_months: int = 6,
        test_months: int = 1,
        n_splits: int = None
    ) -> List[Dict]:
        """
        Perform walk-forward validation.
        
        Args:
            train_months: Training window size
            test_months: Testing window size
            n_splits: Number of splits (auto if None)
        
        Returns:
            List of test results for each split
        """
        df = self.df.copy()
        
        total_months = (df.index[-1] - df.index[0]).days / 30
        if n_splits is None:
            n_splits = int((total_months - train_months) / test_months)
        
        results = []
        
        for i in range(n_splits):
            test_start = df.index[0] + pd.DateOffset(months=train_months + i * test_months)
            test_end = test_start + pd.DateOffset(months=test_months)
            
            if test_end > df.index[-1]:
                break
            
            print(f"\n--- Split {i+1}/{n_splits} ---")
            print(f"Test period: {test_start.strftime('%Y-%m-%d')} to {test_end.strftime('%Y-%m-%d')}")
            
            try:
                split_result = self.run_backtest(
                    start_date=test_start.strftime('%Y-%m-%d'),
                    end_date=test_end.strftime('%Y-%m-%d')
                )
                split_result['split'] = i + 1
                results.append(split_result)
            except Exception as e:
                print(f"Error in split {i+1}: {e}")
        
        return results
    
    def plot_results(
        self,
        results: Dict,
        save_path: str = None
    ):
        """
        Plot backtest results.
        
        Args:
            results: Backtest results dictionary
            save_path: Path to save plot (optional)
        """
        history = results['history']
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
        
        # 1. Net Worth vs Price
        ax1 = axes[0]
        x = range(len(history['net_worth']))
        
        color1 = 'tab:blue'
        ax1.set_ylabel('Net Worth ($)', color=color1)
        ax1.plot(x, history['net_worth'], color=color1, label='Net Worth')
        ax1.axhline(y=self.initial_balance, color='gray', linestyle='--', alpha=0.5)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.fill_between(
            x, self.initial_balance, history['net_worth'],
            where=[nw > self.initial_balance for nw in history['net_worth']],
            color='green', alpha=0.2
        )
        ax1.fill_between(
            x, self.initial_balance, history['net_worth'],
            where=[nw < self.initial_balance for nw in history['net_worth']],
            color='red', alpha=0.2
        )
        
        ax1_twin = ax1.twinx()
        color2 = 'tab:orange'
        ax1_twin.set_ylabel('BTC Price ($)', color=color2)
        ax1_twin.plot(x, history['price'], color=color2, alpha=0.5, label='Price')
        ax1_twin.tick_params(axis='y', labelcolor=color2)
        
        ax1.set_title('Portfolio Value vs Bitcoin Price')
        ax1.legend(loc='upper left')
        ax1_twin.legend(loc='upper right')
        
        # 2. Actions
        ax2 = axes[1]
        actions = history['action']
        colors = ['gray', 'green', 'red']
        action_names = ['Hold', 'Buy', 'Sell']
        
        for i, (color, name) in enumerate(zip(colors, action_names)):
            action_points = [j for j, a in enumerate(actions) if a == i]
            if action_points:
                ax2.scatter(
                    action_points,
                    [history['price'][j] for j in action_points],
                    c=color, label=name, alpha=0.5, s=10
                )
        
        ax2.plot(x, history['price'], color='black', alpha=0.3, linewidth=0.5)
        ax2.set_ylabel('Price ($)')
        ax2.set_title('Trading Actions')
        ax2.legend()
        
        # 3. Drawdown
        ax3 = axes[2]
        net_worth = np.array(history['net_worth'])
        peak = np.maximum.accumulate(net_worth)
        drawdown = (peak - net_worth) / peak * 100
        
        ax3.fill_between(x, 0, drawdown, color='red', alpha=0.3)
        ax3.plot(x, drawdown, color='red', linewidth=0.5)
        ax3.set_ylabel('Drawdown (%)')
        ax3.set_xlabel('Step')
        ax3.set_title('Portfolio Drawdown')
        ax3.invert_yaxis()
        
        # Add summary text
        perf = results['performance']
        summary = (
            f"Return: {perf['total_return']:.2f}%  |  "
            f"Sharpe: {perf['sharpe_ratio']:.2f}  |  "
            f"Max DD: {perf['max_drawdown']:.2f}%  |  "
            f"Win Rate: {perf['win_rate']:.1f}%"
        )
        fig.suptitle(summary, fontsize=12, y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def generate_report(
        self,
        results: Dict,
        output_dir: str = 'reports'
    ) -> str:
        """Generate backtest report."""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = Path(self.model_path).stem
        
        # Remove history for JSON (too large)
        results_for_json = {k: v for k, v in results.items() if k != 'history'}
        
        # Save JSON
        json_path = os.path.join(output_dir, f"backtest_{model_name}_{timestamp}.json")
        with open(json_path, 'w') as f:
            json.dump(results_for_json, f, indent=2)
        
        # Save plot
        plot_path = os.path.join(output_dir, f"backtest_{model_name}_{timestamp}.png")
        self.plot_results(results, save_path=plot_path)
        
        print(f"\nReports saved:")
        print(f"  - {json_path}")
        print(f"  - {plot_path}")
        
        return json_path


def main():
    parser = argparse.ArgumentParser(description='Backtest Trading Model')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='data/processed/test.csv',
                        help='Path to data file')
    parser.add_argument('--vecnorm', type=str, default=None,
                        help='Path to VecNormalize stats')
    parser.add_argument('--start', type=str, default=None,
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None,
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--initial-balance', type=float, default=10000,
                        help='Initial balance')
    parser.add_argument('--fee', type=float, default=0.001,
                        help='Transaction fee (0.001 = 0.1%)')
    parser.add_argument('--walk-forward', action='store_true',
                        help='Run walk-forward validation')
    parser.add_argument('--output', type=str, default='reports',
                        help='Output directory')
    
    args = parser.parse_args()
    
    # Auto-detect vecnorm
    if args.vecnorm is None:
        vecnorm_path = args.model.replace('_final.zip', '_vecnormalize.pkl')
        if os.path.exists(vecnorm_path):
            args.vecnorm = vecnorm_path
    
    # Create backtester
    backtester = Backtester(
        model_path=args.model,
        data_path=args.data,
        initial_balance=args.initial_balance,
        transaction_fee=args.fee,
        vecnorm_path=args.vecnorm
    )
    
    if args.walk_forward:
        print("\n" + "="*60)
        print("WALK-FORWARD VALIDATION")
        print("="*60)
        
        results = backtester.walk_forward_test()
        
        # Summary
        print("\n" + "="*60)
        print("WALK-FORWARD SUMMARY")
        print("="*60)
        
        returns = [r['performance']['total_return'] for r in results]
        sharpes = [r['performance']['sharpe_ratio'] for r in results]
        
        print(f"Splits: {len(results)}")
        print(f"Mean Return: {np.mean(returns):.2f}%")
        print(f"Std Return: {np.std(returns):.2f}%")
        print(f"Mean Sharpe: {np.mean(sharpes):.2f}")
        print(f"Win Rate: {sum(1 for r in returns if r > 0) / len(returns) * 100:.1f}%")
        
    else:
        print("\n" + "="*60)
        print("RUNNING BACKTEST")
        print("="*60)
        
        results = backtester.run_backtest(
            start_date=args.start,
            end_date=args.end
        )
        
        # Print results
        perf = results['performance']
        trade = results['trading']
        comp = results['comparison']
        
        print("\n" + "="*60)
        print("BACKTEST RESULTS")
        print("="*60)
        print(f"\nPeriod: {results['period']['start']} to {results['period']['end']}")
        print(f"Duration: {results['period']['days']} days")
        print(f"\nPerformance:")
        print(f"  Total Return: {perf['total_return']:.2f}%")
        print(f"  Final Net Worth: ${perf['final_net_worth']:,.2f}")
        print(f"  Sharpe Ratio: {perf['sharpe_ratio']:.2f}")
        print(f"  Max Drawdown: {perf['max_drawdown']:.2f}%")
        print(f"  Win Rate: {perf['win_rate']:.1f}%")
        print(f"  Profit Factor: {perf['profit_factor']:.2f}")
        print(f"\nTrading:")
        print(f"  Total Trades: {trade['total_trades']}")
        print(f"  Avg Trade Return: {trade['avg_trade_return']:.2f}%")
        print(f"\nComparison:")
        print(f"  Buy & Hold Return: {comp['buy_hold_return']:.2f}%")
        print(f"  Excess Return: {comp['excess_return']:+.2f}%")
        
        # Generate report
        backtester.generate_report(results, args.output)


if __name__ == "__main__":
    main()
