"""
PPO Trading Agent
==================

Proximal Policy Optimization agent for cryptocurrency trading.
Uses Actor-Critic architecture with discrete action space.

Actions:
    - 0: HOLD (maintain current position)
    - 1: BUY (go long with all available cash)
    - 2: SELL (close all positions)

PPO Clipped Objective:
    L_CLIP = E[min(r(θ) * A, clip(r(θ), 1-ε, 1+ε) * A)]

Key Hyperparameters:
    - Clip range (ε): 0.2
    - Discount (γ): 0.99
    - Learning rate: 3e-4
    - Entropy coefficient: 0.01

Author: [NgocBao]
Date: 2025
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import Tuple, List, Optional, Dict
import os


class ActorCritic(nn.Module):
    """
    Actor-Critic neural network for PPO.
    
    Architecture:
        Shared: Input -> Linear(256) -> ReLU -> Linear(128) -> ReLU -> Linear(64) -> ReLU
        Actor: -> Linear(64) -> Linear(3) -> Softmax (action probabilities)
        Critic: -> Linear(64) -> Linear(1) (state value)
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,
        hidden_dims: List[int] = [256, 128, 64]
    ):
        """
        Initialize Actor-Critic network.
        
        Args:
            state_dim: Dimension of flattened observation
            action_dim: Number of discrete actions
            hidden_dims: Hidden layer sizes
        """
        super(ActorCritic, self).__init__()
        
        # Shared feature extractor
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            state: State tensor
        
        Returns:
            (action_probs, state_value)
        """
        features = self.feature_extractor(state)
        action_probs = self.actor(features)
        state_value = self.critic(features)
        return action_probs, state_value
    
    def act(
        self,
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Select action based on policy.
        
        Args:
            state: Current state
            deterministic: If True, select argmax action
        
        Returns:
            (action, log_prob, state_value)
        """
        action_probs, state_value = self.forward(state)
        dist = Categorical(action_probs)
        
        if deterministic:
            action = action_probs.argmax(dim=-1)
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob, state_value
    
    def evaluate(
        self,
        states: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Args:
            states: Batch of states
            actions: Batch of actions taken
        
        Returns:
            (log_probs, state_values, entropy)
        """
        action_probs, state_values = self.forward(states)
        dist = Categorical(action_probs)
        
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        
        return log_probs, state_values.squeeze(-1), entropy


class PPOAgent:
    """
    PPO Agent for cryptocurrency trading.
    
    Example:
        >>> agent = PPOAgent(state_dim=250)  # 50 timesteps * 5 features
        >>> action = agent.select_action(state)
        >>> agent.store_transition(state, action, reward, next_state, done)
        >>> if agent.is_update_ready():
        ...     metrics = agent.update()
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,
        lr: float = 3e-4,
        gamma: float = 0.99,
        eps_clip: float = 0.2,
        k_epochs: int = 4,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        buffer_size: int = 2048,
        device: str = 'auto'
    ):
        """
        Initialize PPO Agent.
        
        Args:
            state_dim: Dimension of flattened state
            action_dim: Number of actions
            lr: Learning rate
            gamma: Discount factor
            eps_clip: PPO clip parameter
            k_epochs: Number of epochs per update
            entropy_coef: Entropy bonus coefficient
            value_coef: Value loss coefficient
            max_grad_norm: Gradient clipping norm
            buffer_size: Experience buffer size
            device: 'cpu', 'cuda', or 'auto'
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.buffer_size = buffer_size
        
        # Networks
        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        # Experience buffer
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []
    
    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False
    ) -> int:
        """
        Select action given current state.
        
        Args:
            state: Current observation
            deterministic: If True, select greedy action
        
        Returns:
            Selected action index
        """
        state_flat = state.flatten()
        state_tensor = torch.FloatTensor(state_flat).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, log_prob, value = self.policy.act(state_tensor, deterministic)
        
        if not deterministic:
            self.states.append(state_flat)
            self.actions.append(action)
            self.log_probs.append(log_prob.cpu())
            self.values.append(value.cpu())
        
        return action
    
    def store_reward(self, reward: float, done: bool):
        """Store reward and done flag for current transition."""
        self.rewards.append(reward)
        self.dones.append(done)
    
    def is_update_ready(self) -> bool:
        """Check if buffer has enough samples for update."""
        return len(self.states) >= self.buffer_size
    
    def update(self) -> Dict[str, float]:
        """
        Perform PPO update.
        
        Returns:
            Dictionary with training metrics
        """
        # Convert to tensors
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        old_log_probs = torch.stack(self.log_probs).squeeze().to(self.device)
        
        # Compute returns and advantages
        returns = self._compute_returns()
        returns = torch.FloatTensor(returns).to(self.device)
        
        old_values = torch.stack(self.values).squeeze().to(self.device)
        advantages = returns - old_values.detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        
        for _ in range(self.k_epochs):
            log_probs, values, entropy = self.policy.evaluate(states, actions)
            
            # Policy loss (clipped)
            ratios = torch.exp(log_probs - old_log_probs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            value_loss = nn.MSELoss()(values, returns)
            
            # Total loss
            loss = (
                policy_loss 
                + self.value_coef * value_loss 
                - self.entropy_coef * entropy.mean()
            )
            
            # Update
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.mean().item()
        
        # Clear buffer
        self._clear_buffer()
        
        return {
            'policy_loss': total_policy_loss / self.k_epochs,
            'value_loss': total_value_loss / self.k_epochs,
            'entropy': total_entropy / self.k_epochs
        }
    
    def _compute_returns(self) -> List[float]:
        """Compute discounted returns."""
        returns = []
        running_return = 0
        
        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            if done:
                running_return = 0
            running_return = reward + self.gamma * running_return
            returns.insert(0, running_return)
        
        return returns
    
    def _clear_buffer(self):
        """Clear experience buffer."""
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()
    
    def save(self, path: str):
        """Save agent to file."""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'state_dim': self.state_dim,
            'action_dim': self.action_dim
        }, path)
    
    def load(self, path: str):
        """Load agent from file."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


if __name__ == "__main__":
    print("Testing PPO Agent...")
    
    # Create agent
    state_dim = 50 * 5  # window_size * num_features
    agent = PPOAgent(state_dim=state_dim)
    
    print(f"Device: {agent.device}")
    print(f"Policy network:")
    print(agent.policy)
    
    # Test action selection
    dummy_state = np.random.randn(50, 5)
    action = agent.select_action(dummy_state)
    print(f"Selected action: {action}")
    
    # Test deterministic selection
    action_det = agent.select_action(dummy_state, deterministic=True)
    print(f"Deterministic action: {action_det}")
    
    print("Test passed!")
