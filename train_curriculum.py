"""
Curriculum Learning Training Script
====================================

Train a PPO agent through progressive difficulty levels.

Workflow:
    Phase 1 (Easy): 100K steps - Learn basic trading (no fees)
    Phase 2 (Medium): 200K steps - Learn strategy (0.01% fee)
    Phase 3 (Hard): 200K steps - Pro trading (full complexity)

Usage:
    # Train full curriculum
    python train_curriculum.py
    
    # Train specific phase
    python train_curriculum.py --phase 2 --resume checkpoints/phase1_final.zip
    
    # Custom timesteps
    python train_curriculum.py --timesteps 500000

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
import yaml

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback, 
    EvalCallback,
    BaseCallback
)
from stable_baselines3.common.monitor import Monitor

# Try to import RecurrentPPO, fall back to standard PPO
try:
    from sb3_contrib import RecurrentPPO
    USE_RECURRENT = True
except ImportError:
    from stable_baselines3 import PPO as RecurrentPPO
    USE_RECURRENT = False
    print("sb3-contrib not installed, using standard PPO")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.envs.bitcoin_advanced_env import BitcoinAdvancedEnv, create_bitcoin_env


class CurriculumCallback(BaseCallback):
    """
    Callback for tracking curriculum learning progress.
    """
    
    def __init__(
        self,
        check_freq: int = 2000,
        phase_name: str = "Phase 1",
        verbose: int = 1
    ):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.phase_name = phase_name
        self.episode_rewards = []
        self.episode_lengths = []
    
    def _on_step(self) -> bool:
        # Collect episode rewards
        if len(self.model.ep_info_buffer) > 0:
            for info in self.model.ep_info_buffer:
                self.episode_rewards.append(info['r'])
                self.episode_lengths.append(info['l'])
        
        # Log progress
        if self.n_calls % self.check_freq == 0:
            if len(self.episode_rewards) > 0:
                mean_reward = np.mean(self.episode_rewards[-100:])
                mean_length = np.mean(self.episode_lengths[-100:])
                
                print(f"\n{'='*60}")
                print(f"{self.phase_name} - Step {self.num_timesteps:,}")
                print(f"  Mean Reward (last 100): {mean_reward:.2f}")
                print(f"  Mean Length: {mean_length:.0f}")
                print(f"  Total Episodes: {len(self.episode_rewards)}")
                print(f"{'='*60}")
        
        return True
    
    def get_summary(self) -> dict:
        """Get training summary."""
        return {
            'total_episodes': len(self.episode_rewards),
            'mean_reward': float(np.mean(self.episode_rewards)) if self.episode_rewards else 0,
            'std_reward': float(np.std(self.episode_rewards)) if self.episode_rewards else 0,
            'max_reward': float(np.max(self.episode_rewards)) if self.episode_rewards else 0,
            'min_reward': float(np.min(self.episode_rewards)) if self.episode_rewards else 0
        }


def load_config(config_path: str = "configs/ppo_config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_env(data_path: str, difficulty: int = 1) -> VecNormalize:
    """
    Create and wrap environment.
    
    Returns:
        VecNormalize wrapped environment
    """
    def make_env():
        env = create_bitcoin_env(
            data_path=data_path,
            difficulty_level=difficulty,
            initial_balance=10000.0,
            window_size=50
        )
        return Monitor(env)
    
    env = DummyVecEnv([make_env])
    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99
    )
    
    return env


def train_phase(
    phase: int,
    timesteps: int,
    data_path: str,
    checkpoint_dir: str,
    resume_path: str = None,
    vecnorm_path: str = None
) -> dict:
    """
    Train a single phase of curriculum learning.
    
    Args:
        phase: Difficulty level (1, 2, or 3)
        timesteps: Training timesteps
        data_path: Path to training data
        checkpoint_dir: Directory for checkpoints
        resume_path: Path to resume from (optional)
        vecnorm_path: Path to VecNormalize stats (optional)
    
    Returns:
        Training metrics
    """
    phase_name = f"Phase {phase}"
    print(f"\n{'='*60}")
    print(f"Starting {phase_name}")
    print(f"Difficulty: {phase}, Timesteps: {timesteps:,}")
    print(f"{'='*60}\n")
    
    # Create environment
    env = create_env(data_path, difficulty=phase)
    
    # Load VecNormalize stats if resuming
    if vecnorm_path and os.path.exists(vecnorm_path):
        env = VecNormalize.load(vecnorm_path, env.venv)
        print(f"Loaded VecNormalize from {vecnorm_path}")
    
    # Create or load model
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from {resume_path}")
        model = RecurrentPPO.load(resume_path, env=env)
    else:
        # Policy kwargs for RecurrentPPO
        policy_kwargs = {
            'net_arch': dict(pi=[256, 128], vf=[256, 128])
        }
        
        if USE_RECURRENT:
            policy_kwargs['lstm_hidden_size'] = 256
            policy_kwargs['n_lstm_layers'] = 1
            policy = 'MlpLstmPolicy'
        else:
            policy = 'MlpPolicy'
        
        model = RecurrentPPO(
            policy=policy,
            env=env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log="logs/tensorboard",
            verbose=1
        )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=checkpoint_dir,
        name_prefix=f"phase{phase}"
    )
    
    curriculum_callback = CurriculumCallback(
        check_freq=2000,
        phase_name=phase_name
    )
    
    # Train
    model.learn(
        total_timesteps=timesteps,
        callback=[checkpoint_callback, curriculum_callback],
        progress_bar=True
    )
    
    # Save final model and VecNormalize
    final_model_path = os.path.join(checkpoint_dir, f"phase{phase}_final.zip")
    final_vecnorm_path = os.path.join(checkpoint_dir, f"phase{phase}_vecnormalize.pkl")
    
    model.save(final_model_path)
    env.save(final_vecnorm_path)
    
    print(f"\nSaved model to {final_model_path}")
    print(f"Saved VecNormalize to {final_vecnorm_path}")
    
    # Evaluate
    metrics = evaluate_model(model, env, n_episodes=10)
    metrics.update(curriculum_callback.get_summary())
    
    # Save metrics
    metrics_path = os.path.join(checkpoint_dir, f"phase{phase}_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    env.close()
    
    return metrics


def evaluate_model(model, env, n_episodes: int = 10) -> dict:
    """
    Evaluate trained model.
    
    Returns:
        Evaluation metrics
    """
    episode_rewards = []
    episode_lengths = []
    final_net_worths = []
    
    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0
        
        # For RecurrentPPO
        if USE_RECURRENT:
            lstm_states = None
            episode_starts = np.ones((1,), dtype=bool)
        
        while not done:
            if USE_RECURRENT:
                action, lstm_states = model.predict(
                    obs, 
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True
                )
                episode_starts = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=True)
            
            obs, reward, done, info = env.step(action)
            episode_reward += reward[0]
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Get final net worth from unnormalized env
        base_env = env.venv.envs[0].env
        final_net_worths.append(base_env.net_worth)
    
    return {
        'n_episodes': n_episodes,
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'mean_episode_length': float(np.mean(episode_lengths)),
        'mean_final_net_worth': float(np.mean(final_net_worths)),
        'roi_percent': float((np.mean(final_net_worths) - 10000) / 10000 * 100)
    }


def main():
    parser = argparse.ArgumentParser(description='Train PPO with Curriculum Learning')
    parser.add_argument('--phase', type=int, default=None,
                        help='Specific phase to train (1, 2, or 3)')
    parser.add_argument('--timesteps', type=int, default=None,
                        help='Override timesteps for phase')
    parser.add_argument('--data', type=str, default='data/processed/train.csv',
                        help='Path to training data')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to model checkpoint to resume from')
    parser.add_argument('--config', type=str, default='configs/ppo_config.yaml',
                        help='Path to config file')
    parser.add_argument('--output', type=str, default='checkpoints',
                        help='Output directory for checkpoints')
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(args.output, exist_ok=True)
    os.makedirs('logs/tensorboard', exist_ok=True)
    
    # Load config
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        config = {
            'curriculum': {
                'phases': [
                    {'difficulty': 1, 'timesteps': 100000},
                    {'difficulty': 2, 'timesteps': 200000},
                    {'difficulty': 3, 'timesteps': 200000}
                ]
            }
        }
    
    # Train specific phase or full curriculum
    if args.phase is not None:
        phases_to_train = [args.phase]
    else:
        phases_to_train = [1, 2, 3]
    
    results = {}
    prev_model_path = args.resume
    prev_vecnorm_path = None
    
    for phase in phases_to_train:
        # Get timesteps
        if args.timesteps:
            timesteps = args.timesteps
        else:
            phase_config = config['curriculum']['phases'][phase - 1]
            timesteps = phase_config.get('timesteps', 100000)
        
        # Update paths from previous phase
        if prev_model_path is None and phase > 1:
            prev_model_path = os.path.join(args.output, f"phase{phase-1}_final.zip")
            prev_vecnorm_path = os.path.join(args.output, f"phase{phase-1}_vecnormalize.pkl")
        
        # Train phase
        metrics = train_phase(
            phase=phase,
            timesteps=timesteps,
            data_path=args.data,
            checkpoint_dir=args.output,
            resume_path=prev_model_path if phase > 1 else None,
            vecnorm_path=prev_vecnorm_path if phase > 1 else None
        )
        
        results[f'phase_{phase}'] = metrics
        
        # Update for next phase
        prev_model_path = os.path.join(args.output, f"phase{phase}_final.zip")
        prev_vecnorm_path = os.path.join(args.output, f"phase{phase}_vecnormalize.pkl")
    
    # Save final results
    results_path = os.path.join(args.output, 'curriculum_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("CURRICULUM TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to {results_path}")
    
    for phase, metrics in results.items():
        print(f"\n{phase}:")
        print(f"  Mean Reward: {metrics['mean_reward']:.2f}")
        print(f"  ROI: {metrics['roi_percent']:.2f}%")


if __name__ == "__main__":
    main()
