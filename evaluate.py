"""
Model Evaluation Script
========================

Comprehensive evaluation of trained PPO trading models.

Features:
    - Performance metrics (Sharpe, Drawdown, Win Rate)
    - Trading analysis (PnL, trade frequency)
    - Visualization generation
    - Comparison with baselines

Usage:
    python evaluate.py --model checkpoints/phase3_final.zip
    python evaluate.py --model checkpoints/phase3_final.zip --data data/processed/test.csv
    python evaluate.py --model checkpoints/phase3_final.zip --compare

Author: [Your Name]
Date: 2025
"""

import argparse
import os
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

try:
    from sb3_contrib import RecurrentPPO
    USE_RECURRENT = True
except ImportError:
    from stable_baselines3 import PPO as RecurrentPPO
    USE_RECURRENT = False

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.envs.bitcoin_advanced_env import BitcoinAdvancedEnv, create_bitcoin_env
from src.utils.metrics import TradingMetrics


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and visualization.
    """
    
    def __init__(
        self,
        model_path: str,
        vecnorm_path: str = None,
        data_path: str = 'data/processed/test.csv',
        output_dir: str = 'reports'
    ):
        self.model_path = model_path
        self.vecnorm_path = vecnorm_path
        self.data_path = data_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Load model
        self.model = RecurrentPPO.load(model_path)
        self.model_name = Path(model_path).stem
        
        print(f"Loaded model: {model_path}")
    
    def _create_env(self, difficulty: int = 3) -> VecNormalize:
        """Create evaluation environment."""
        def make_env():
            env = create_bitcoin_env(
                data_path=self.data_path,
                difficulty_level=difficulty,
                initial_balance=10000.0,
                window_size=50
            )
            return Monitor(env)
        
        env = DummyVecEnv([make_env])
        
        if self.vecnorm_path and os.path.exists(self.vecnorm_path):
            env = VecNormalize.load(self.vecnorm_path, env)
            env.training = False
            env.norm_reward = False
        else:
            env = VecNormalize(env, training=False, norm_reward=False)
        
        return env
    
    def run_evaluation(self, n_episodes: int = 10) -> dict:
        """
        Run comprehensive evaluation.
        
        Returns:
            Dictionary of evaluation metrics
        """
        env = self._create_env()
        
        all_rewards = []
        all_net_worths = []
        all_actions = []
        all_trades = []
        
        for ep in range(n_episodes):
            obs = env.reset()
            done = False
            
            episode_rewards = []
            episode_net_worths = [10000.0]  # Initial balance
            episode_actions = []
            
            if USE_RECURRENT:
                lstm_states = None
                episode_starts = np.ones((1,), dtype=bool)
            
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
                
                episode_rewards.append(reward[0])
                episode_actions.append(action[0])
                
                # Get net worth from base env
                base_env = env.venv.envs[0].env
                episode_net_worths.append(base_env.net_worth)
            
            all_rewards.append(sum(episode_rewards))
            all_net_worths.append(episode_net_worths)
            all_actions.append(episode_actions)
            
            # Collect trade info
            base_env = env.venv.envs[0].env
            all_trades.append({
                'total_trades': base_env.total_trades,
                'winning_trades': base_env.winning_trades,
                'trade_history': getattr(base_env, 'trade_history', [])
            })
            
            print(f"Episode {ep+1}/{n_episodes}: "
                  f"Reward={sum(episode_rewards):.2f}, "
                  f"Final Net Worth=${episode_net_worths[-1]:,.2f}")
        
        env.close()
        
        # Calculate metrics
        metrics = self._calculate_metrics(
            all_rewards, all_net_worths, all_actions, all_trades
        )
        
        return metrics
    
    def _calculate_metrics(
        self,
        rewards: list,
        net_worths: list,
        actions: list,
        trades: list
    ) -> dict:
        """Calculate comprehensive metrics."""
        # Flatten net worths for overall metrics
        all_values = [nw for episode_nw in net_worths for nw in episode_nw]
        
        # Performance metrics
        final_values = [nw[-1] for nw in net_worths]
        returns = [(v - 10000) / 10000 for v in final_values]
        
        # Calculate Sharpe on episode-level returns
        mean_return = np.mean(returns)
        std_return = np.std(returns) + 1e-8
        sharpe_ratio = mean_return / std_return * np.sqrt(252)  # Annualized
        
        # Maximum drawdown (worst episode)
        max_drawdowns = []
        for nw in net_worths:
            nw_array = np.array(nw)
            peak = np.maximum.accumulate(nw_array)
            drawdowns = (peak - nw_array) / peak
            max_drawdowns.append(np.max(drawdowns))
        
        # Win rate
        total_trades = sum(t['total_trades'] for t in trades)
        winning_trades = sum(t['winning_trades'] for t in trades)
        win_rate = winning_trades / max(total_trades, 1)
        
        # Action distribution
        all_actions = [a for ep_actions in actions for a in ep_actions]
        action_counts = np.bincount(all_actions, minlength=3)
        action_pcts = action_counts / len(all_actions) * 100
        
        metrics = {
            'n_episodes': len(rewards),
            'performance': {
                'mean_reward': float(np.mean(rewards)),
                'std_reward': float(np.std(rewards)),
                'mean_final_net_worth': float(np.mean(final_values)),
                'std_final_net_worth': float(np.std(final_values)),
                'mean_roi_percent': float(mean_return * 100),
                'sharpe_ratio': float(sharpe_ratio),
                'sortino_ratio': float(self._calculate_sortino(returns)),
                'max_drawdown': float(np.mean(max_drawdowns)),
                'win_rate': float(win_rate)
            },
            'trading': {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'trades_per_episode': total_trades / len(rewards),
                'action_distribution': {
                    'hold_pct': float(action_pcts[0]),
                    'buy_pct': float(action_pcts[1]),
                    'sell_pct': float(action_pcts[2])
                }
            },
            'best_episode': {
                'reward': float(np.max(rewards)),
                'final_net_worth': float(np.max(final_values)),
                'roi_percent': float(np.max(returns) * 100)
            },
            'worst_episode': {
                'reward': float(np.min(rewards)),
                'final_net_worth': float(np.min(final_values)),
                'roi_percent': float(np.min(returns) * 100)
            }
        }
        
        return metrics
    
    def _calculate_sortino(self, returns: list) -> float:
        """Calculate Sortino ratio."""
        mean_return = np.mean(returns)
        negative_returns = [r for r in returns if r < 0]
        
        if len(negative_returns) == 0:
            return float('inf')
        
        downside_std = np.std(negative_returns) + 1e-8
        return mean_return / downside_std * np.sqrt(252)
    
    def generate_report(self, metrics: dict) -> str:
        """
        Generate evaluation report.
        
        Returns:
            Path to saved report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"evaluation_{self.model_name}_{timestamp}"
        
        # Save JSON metrics
        json_path = os.path.join(self.output_dir, f"{report_name}.json")
        with open(json_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Generate markdown report
        md_content = self._generate_markdown_report(metrics)
        md_path = os.path.join(self.output_dir, f"{report_name}.md")
        with open(md_path, 'w') as f:
            f.write(md_content)
        
        print(f"\nReports saved:")
        print(f"  - {json_path}")
        print(f"  - {md_path}")
        
        return md_path
    
    def _generate_markdown_report(self, metrics: dict) -> str:
        """Generate markdown report."""
        perf = metrics['performance']
        trading = metrics['trading']
        best = metrics['best_episode']
        worst = metrics['worst_episode']
        
        report = f"""# Model Evaluation Report

**Model:** `{self.model_name}`  
**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Data:** `{self.data_path}`  
**Episodes:** {metrics['n_episodes']}

---

## Performance Summary

| Metric | Value |
|--------|-------|
| Mean ROI | {perf['mean_roi_percent']:.2f}% |
| Sharpe Ratio | {perf['sharpe_ratio']:.3f} |
| Sortino Ratio | {perf['sortino_ratio']:.3f} |
| Max Drawdown | {perf['max_drawdown']*100:.2f}% |
| Win Rate | {perf['win_rate']*100:.1f}% |

## Financial Results

| Metric | Value |
|--------|-------|
| Mean Final Net Worth | ${perf['mean_final_net_worth']:,.2f} |
| Std Final Net Worth | ${perf['std_final_net_worth']:,.2f} |
| Mean Reward | {perf['mean_reward']:.2f} |

## Trading Analysis

| Metric | Value |
|--------|-------|
| Total Trades | {trading['total_trades']:,} |
| Winning Trades | {trading['winning_trades']:,} |
| Trades per Episode | {trading['trades_per_episode']:.1f} |

### Action Distribution

| Action | Percentage |
|--------|------------|
| Hold | {trading['action_distribution']['hold_pct']:.1f}% |
| Buy | {trading['action_distribution']['buy_pct']:.1f}% |
| Sell | {trading['action_distribution']['sell_pct']:.1f}% |

## Episode Range

### Best Episode
- ROI: **{best['roi_percent']:.2f}%**
- Final Net Worth: **${best['final_net_worth']:,.2f}**

### Worst Episode
- ROI: **{worst['roi_percent']:.2f}%**
- Final Net Worth: **${worst['final_net_worth']:,.2f}**

---

*Generated by Crypto-RL-Trading-Portfolio*
"""
        return report
    
    def plot_results(
        self,
        net_worths: list = None,
        save: bool = True
    ) -> None:
        """Generate visualization plots."""
        if net_worths is None:
            # Run quick evaluation to get data
            env = self._create_env()
            net_worths = []
            
            for _ in range(5):
                obs = env.reset()
                done = False
                episode_nw = [10000.0]
                
                if USE_RECURRENT:
                    lstm_states = None
                    episode_starts = np.ones((1,), dtype=bool)
                
                while not done:
                    if USE_RECURRENT:
                        action, lstm_states = self.model.predict(
                            obs, state=lstm_states,
                            episode_start=episode_starts,
                            deterministic=True
                        )
                        episode_starts = np.zeros((1,), dtype=bool)
                    else:
                        action, _ = self.model.predict(obs, deterministic=True)
                    
                    obs, _, done, _ = env.step(action)
                    base_env = env.venv.envs[0].env
                    episode_nw.append(base_env.net_worth)
                
                net_worths.append(episode_nw)
            
            env.close()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Net worth over time
        ax1 = axes[0, 0]
        for i, nw in enumerate(net_worths):
            ax1.plot(nw, alpha=0.7, label=f'Episode {i+1}')
        ax1.axhline(y=10000, color='red', linestyle='--', label='Initial')
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Net Worth ($)')
        ax1.set_title('Portfolio Value Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Final returns distribution
        ax2 = axes[0, 1]
        final_values = [nw[-1] for nw in net_worths]
        returns = [(v - 10000) / 10000 * 100 for v in final_values]
        ax2.bar(range(len(returns)), returns, color=['green' if r > 0 else 'red' for r in returns])
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Return (%)')
        ax2.set_title('Episode Returns')
        ax2.grid(True, alpha=0.3)
        
        # Drawdown
        ax3 = axes[1, 0]
        for i, nw in enumerate(net_worths):
            nw_array = np.array(nw)
            peak = np.maximum.accumulate(nw_array)
            drawdown = (peak - nw_array) / peak * 100
            ax3.plot(drawdown, alpha=0.7)
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Drawdown (%)')
        ax3.set_title('Portfolio Drawdown')
        ax3.grid(True, alpha=0.3)
        
        # Summary stats
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        sharpe = mean_return / (std_return + 1e-8) * np.sqrt(252)
        max_dd = max([
            np.max((np.maximum.accumulate(np.array(nw)) - np.array(nw)) / np.maximum.accumulate(np.array(nw)))
            for nw in net_worths
        ]) * 100
        
        summary_text = f"""
        Model: {self.model_name}
        
        Performance Summary
        ─────────────────────
        Mean Return: {mean_return:.2f}%
        Std Return: {std_return:.2f}%
        Sharpe Ratio: {sharpe:.3f}
        Max Drawdown: {max_dd:.2f}%
        
        Best Episode: {max(returns):.2f}%
        Worst Episode: {min(returns):.2f}%
        """
        ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes,
                fontsize=11, verticalalignment='center', fontfamily='monospace')
        
        plt.tight_layout()
        
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fig_path = os.path.join(
                self.output_dir, 
                f"evaluation_{self.model_name}_{timestamp}.png"
            )
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved: {fig_path}")
        
        plt.show()


def compare_with_baselines(
    model_path: str,
    data_path: str,
    output_dir: str = 'reports'
) -> dict:
    """
    Compare model with baseline strategies.
    
    Baselines:
        - Buy and Hold
        - Random Trading
    """
    # Load test data
    df = pd.read_csv(data_path)
    prices = df['close'].values
    
    # Calculate Buy and Hold
    initial_btc = 10000 / prices[0]
    buy_hold_final = initial_btc * prices[-1]
    buy_hold_return = (buy_hold_final - 10000) / 10000 * 100
    
    # Random strategy (simulate)
    np.random.seed(42)
    random_returns = []
    for _ in range(10):
        balance = 10000
        btc = 0
        for i in range(1, len(prices)):
            action = np.random.choice([0, 1, 2])  # Hold, Buy, Sell
            if action == 1 and balance > 0:  # Buy
                btc = balance * 0.5 / prices[i]
                balance *= 0.5
            elif action == 2 and btc > 0:  # Sell
                balance += btc * 0.5 * prices[i]
                btc *= 0.5
        final_value = balance + btc * prices[-1]
        random_returns.append((final_value - 10000) / 10000 * 100)
    
    random_mean = np.mean(random_returns)
    
    # Evaluate model
    evaluator = ModelEvaluator(model_path, data_path=data_path, output_dir=output_dir)
    model_metrics = evaluator.run_evaluation(n_episodes=5)
    model_return = model_metrics['performance']['mean_roi_percent']
    
    comparison = {
        'model': {
            'name': Path(model_path).stem,
            'return_pct': model_return,
            'sharpe': model_metrics['performance']['sharpe_ratio']
        },
        'buy_and_hold': {
            'return_pct': buy_hold_return
        },
        'random': {
            'return_pct': random_mean
        },
        'improvement_vs_buy_hold': model_return - buy_hold_return,
        'improvement_vs_random': model_return - random_mean
    }
    
    print("\n" + "="*60)
    print("COMPARISON WITH BASELINES")
    print("="*60)
    print(f"\nModel ({comparison['model']['name']}): {model_return:.2f}%")
    print(f"Buy & Hold: {buy_hold_return:.2f}%")
    print(f"Random: {random_mean:.2f}%")
    print(f"\nImprovement vs Buy & Hold: {comparison['improvement_vs_buy_hold']:+.2f}%")
    print(f"Improvement vs Random: {comparison['improvement_vs_random']:+.2f}%")
    
    return comparison


def main():
    parser = argparse.ArgumentParser(description='Evaluate Trading Model')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--vecnorm', type=str, default=None,
                        help='Path to VecNormalize stats')
    parser.add_argument('--data', type=str, default='data/processed/test.csv',
                        help='Path to test data')
    parser.add_argument('--episodes', type=int, default=10,
                        help='Number of evaluation episodes')
    parser.add_argument('--output', type=str, default='reports',
                        help='Output directory for reports')
    parser.add_argument('--compare', action='store_true',
                        help='Compare with baseline strategies')
    parser.add_argument('--plot', action='store_true',
                        help='Generate plots')
    
    args = parser.parse_args()
    
    # Auto-detect vecnorm path
    if args.vecnorm is None:
        vecnorm_path = args.model.replace('.zip', '_vecnormalize.pkl')
        vecnorm_path = vecnorm_path.replace('_final', '_vecnormalize')
        if os.path.exists(vecnorm_path):
            args.vecnorm = vecnorm_path
    
    # Run evaluation
    evaluator = ModelEvaluator(
        model_path=args.model,
        vecnorm_path=args.vecnorm,
        data_path=args.data,
        output_dir=args.output
    )
    
    print("\n" + "="*60)
    print("RUNNING EVALUATION")
    print("="*60 + "\n")
    
    metrics = evaluator.run_evaluation(n_episodes=args.episodes)
    
    # Print summary
    perf = metrics['performance']
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Mean ROI: {perf['mean_roi_percent']:.2f}%")
    print(f"Sharpe Ratio: {perf['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {perf['max_drawdown']*100:.2f}%")
    print(f"Win Rate: {perf['win_rate']*100:.1f}%")
    print(f"Mean Final Net Worth: ${perf['mean_final_net_worth']:,.2f}")
    
    # Generate report
    evaluator.generate_report(metrics)
    
    # Compare with baselines
    if args.compare:
        compare_with_baselines(args.model, args.data, args.output)
    
    # Generate plots
    if args.plot:
        evaluator.plot_results()


if __name__ == "__main__":
    main()
