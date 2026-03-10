"""
Quick Start Demo Script
========================

Interactive demonstration of the trained trading agent.

Usage:
    # Run with default model
    python quickstart.py
    
    # Specify model
    python quickstart.py --model checkpoints/phase3_final.zip
    
    # Interactive mode
    python quickstart.py --interactive

Author: [Your Name]
Date: 2025
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from sb3_contrib import RecurrentPPO
    USE_RECURRENT = True
except ImportError:
    from stable_baselines3 import PPO as RecurrentPPO
    USE_RECURRENT = False

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from src.envs.bitcoin_advanced_env import create_bitcoin_env


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   ██████╗██████╗ ██╗   ██╗██████╗ ████████╗ ██████╗          ║
║  ██╔════╝██╔══██╗╚██╗ ██╔╝██╔══██╗╚══██╔══╝██╔═══██╗         ║
║  ██║     ██████╔╝ ╚████╔╝ ██████╔╝   ██║   ██║   ██║         ║
║  ██║     ██╔══██╗  ╚██╔╝  ██╔═══╝    ██║   ██║   ██║         ║
║  ╚██████╗██║  ██║   ██║   ██║        ██║   ╚██████╔╝         ║
║   ╚═════╝╚═╝  ╚═╝   ╚═╝   ╚═╝        ╚═╝    ╚═════╝          ║
║                                                              ║
║          🤖 RL TRADING PORTFOLIO - QUICK START 🤖            ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


class TradingDemo:
    """
    Interactive trading demonstration.
    """
    
    def __init__(
        self,
        model_path: str,
        data_path: str = 'data/processed/test.csv',
        vecnorm_path: str = None
    ):
        self.model_path = model_path
        self.data_path = data_path
        self.vecnorm_path = vecnorm_path
        
        self._load_model()
        self._load_data()
    
    def _load_model(self):
        """Load trained model."""
        print(f"Loading model from {self.model_path}...")
        self.model = RecurrentPPO.load(self.model_path)
        print("Model loaded successfully!")
    
    def _load_data(self):
        """Load market data."""
        if os.path.exists(self.data_path):
            print(f"Loading data from {self.data_path}...")
            self.df = pd.read_csv(self.data_path)
            print(f"Loaded {len(self.df)} data points")
        else:
            print(f"Warning: Data file not found at {self.data_path}")
            self.df = None
    
    def _create_env(self, difficulty: int = 3):
        """Create trading environment."""
        def make_env():
            return create_bitcoin_env(
                data_path=self.data_path,
                difficulty_level=difficulty,
                initial_balance=10000.0,
                window_size=50
            )
        
        env = DummyVecEnv([make_env])
        
        if self.vecnorm_path and os.path.exists(self.vecnorm_path):
            env = VecNormalize.load(self.vecnorm_path, env)
            env.training = False
            env.norm_reward = False
        else:
            env = VecNormalize(env, training=False, norm_reward=False)
        
        return env
    
    def run_demo(self, visualize: bool = True, delay: float = 0.1):
        """
        Run trading demonstration.
        
        Args:
            visualize: Show step-by-step output
            delay: Delay between steps (for visualization)
        """
        print("\n" + "="*60)
        print("STARTING TRADING DEMO")
        print("="*60)
        print(f"Initial Balance: $10,000")
        print(f"Data: {self.data_path}")
        print("="*60 + "\n")
        
        env = self._create_env()
        obs = env.reset()
        done = False
        
        step = 0
        total_reward = 0
        actions_taken = []
        
        if USE_RECURRENT:
            lstm_states = None
            episode_starts = np.ones((1,), dtype=bool)
        
        action_names = ['HOLD', 'BUY', 'SELL']
        action_colors = ['\033[90m', '\033[92m', '\033[91m']  # Gray, Green, Red
        reset_color = '\033[0m'
        
        while not done:
            # Get action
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
            
            # Execute action
            obs, reward, done, info = env.step(action)
            
            step += 1
            total_reward += reward[0]
            actions_taken.append(action[0])
            
            # Get env state
            base_env = env.venv.envs[0].env
            net_worth = base_env.net_worth
            btc_held = base_env.btc_held
            
            if visualize:
                action_name = action_names[action[0]]
                color = action_colors[action[0]]
                
                print(f"Step {step:4d} | "
                      f"Action: {color}{action_name:4s}{reset_color} | "
                      f"Net Worth: ${net_worth:12,.2f} | "
                      f"BTC: {btc_held:.6f} | "
                      f"Reward: {reward[0]:+.4f}")
                
                if delay > 0:
                    time.sleep(delay)
        
        env.close()
        
        # Summary
        final_net_worth = net_worth
        roi = (final_net_worth - 10000) / 10000 * 100
        
        action_counts = np.bincount(actions_taken, minlength=3)
        
        print("\n" + "="*60)
        print("DEMO COMPLETE")
        print("="*60)
        print(f"\n📊 RESULTS:")
        print(f"   Initial Balance: $10,000.00")
        print(f"   Final Net Worth: ${final_net_worth:,.2f}")
        print(f"   Total Return:    {roi:+.2f}%")
        print(f"   Total Reward:    {total_reward:.2f}")
        print(f"\n📈 ACTIONS:")
        print(f"   Hold: {action_counts[0]} ({action_counts[0]/step*100:.1f}%)")
        print(f"   Buy:  {action_counts[1]} ({action_counts[1]/step*100:.1f}%)")
        print(f"   Sell: {action_counts[2]} ({action_counts[2]/step*100:.1f}%)")
        print(f"   Total Steps: {step}")
        
        return {
            'final_net_worth': final_net_worth,
            'roi_percent': roi,
            'total_reward': total_reward,
            'total_steps': step,
            'actions': action_counts.tolist()
        }
    
    def interactive_mode(self):
        """Run interactive trading session."""
        print("\n" + "="*60)
        print("INTERACTIVE MODE")
        print("="*60)
        print("Commands:")
        print("  [Enter] - Execute agent's recommended action")
        print("  h       - Force HOLD")
        print("  b       - Force BUY")
        print("  s       - Force SELL")
        print("  q       - Quit")
        print("="*60 + "\n")
        
        env = self._create_env()
        obs = env.reset()
        done = False
        
        if USE_RECURRENT:
            lstm_states = None
            episode_starts = np.ones((1,), dtype=bool)
        
        action_names = ['HOLD', 'BUY', 'SELL']
        step = 0
        
        while not done:
            # Get recommended action
            if USE_RECURRENT:
                recommended, lstm_states = self.model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True
                )
                episode_starts = np.zeros((1,), dtype=bool)
            else:
                recommended, _ = self.model.predict(obs, deterministic=True)
            
            # Get env state
            base_env = env.venv.envs[0].env
            
            print(f"\n--- Step {step + 1} ---")
            print(f"Net Worth: ${base_env.net_worth:,.2f}")
            print(f"BTC Held:  {base_env.btc_held:.6f}")
            print(f"Recommended: {action_names[recommended[0]]}")
            
            # Get user input
            user_input = input("Action [Enter/h/b/s/q]: ").strip().lower()
            
            if user_input == 'q':
                print("Exiting interactive mode...")
                break
            elif user_input == 'h':
                action = np.array([0])
            elif user_input == 'b':
                action = np.array([1])
            elif user_input == 's':
                action = np.array([2])
            else:
                action = recommended
            
            # Execute action
            obs, reward, done, info = env.step(action)
            step += 1
            
            print(f"Executed: {action_names[action[0]]}")
            print(f"Reward: {reward[0]:+.4f}")
        
        env.close()
        print("\nInteractive session ended.")


def check_prerequisites() -> bool:
    """Check if required files exist."""
    issues = []
    
    # Check for model
    model_paths = [
        'checkpoints/phase3_final.zip',
        'checkpoints/phase2_final.zip',
        'checkpoints/phase1_final.zip'
    ]
    model_found = any(os.path.exists(p) for p in model_paths)
    if not model_found:
        issues.append("No trained model found in checkpoints/")
    
    # Check for data
    data_paths = [
        'data/processed/test.csv',
        'data/processed/train.csv',
        'data/raw/btcusd.csv'
    ]
    data_found = any(os.path.exists(p) for p in data_paths)
    if not data_found:
        issues.append("No data files found in data/")
    
    if issues:
        print("\n⚠️  PREREQUISITES NOT MET:")
        for issue in issues:
            print(f"   - {issue}")
        print("\nTo get started:")
        print("   1. Run: python scripts/download_data.py")
        print("   2. Run: python train_curriculum.py")
        return False
    
    return True


def find_best_model() -> str:
    """Find the best available model."""
    model_paths = [
        ('checkpoints/phase3_final.zip', 'Phase 3 (Advanced)'),
        ('checkpoints/phase2_final.zip', 'Phase 2 (Medium)'),
        ('checkpoints/phase1_final.zip', 'Phase 1 (Basic)'),
    ]
    
    for path, name in model_paths:
        if os.path.exists(path):
            print(f"Found model: {name}")
            return path
    
    return None


def main():
    print(BANNER)
    
    parser = argparse.ArgumentParser(description='Quick Start Demo')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='data/processed/test.csv',
                        help='Path to data file')
    parser.add_argument('--vecnorm', type=str, default=None,
                        help='Path to VecNormalize stats')
    parser.add_argument('--interactive', action='store_true',
                        help='Run interactive mode')
    parser.add_argument('--no-visual', action='store_true',
                        help='Disable step-by-step visualization')
    parser.add_argument('--delay', type=float, default=0.05,
                        help='Delay between steps (seconds)')
    
    args = parser.parse_args()
    
    # Find model if not specified
    if args.model is None:
        args.model = find_best_model()
        if args.model is None:
            print("\n❌ No trained model found!")
            print("Please train a model first:")
            print("   python train_curriculum.py")
            return
    
    # Auto-detect vecnorm
    if args.vecnorm is None:
        vecnorm_path = args.model.replace('_final.zip', '_vecnormalize.pkl')
        if os.path.exists(vecnorm_path):
            args.vecnorm = vecnorm_path
    
    # Create demo
    demo = TradingDemo(
        model_path=args.model,
        data_path=args.data,
        vecnorm_path=args.vecnorm
    )
    
    if args.interactive:
        demo.interactive_mode()
    else:
        demo.run_demo(
            visualize=not args.no_visual,
            delay=args.delay
        )


if __name__ == "__main__":
    main()
