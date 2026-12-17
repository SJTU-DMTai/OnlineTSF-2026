"""Action-conditioned dueling Double DQN."""

from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn

from ..decision.actions import positive_integer
from .common import RLConfig, ReplayAgent, state_tower


@dataclass(frozen=True)
class DQNConfig(RLConfig):
    action_space_mode: str = "catalog"
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    exploration_fraction: float = 0.25
    epsilon_decay_steps: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.action_space_mode not in ("catalog", "grid"):
            raise ValueError("action_space_mode must be catalog or grid")
        if self.epsilon_decay_steps is not None:
            positive_integer(self.epsilon_decay_steps, "rl.epsilon_decay_steps")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("epsilon must satisfy 0 <= end <= start <= 1")
        if not 0 < self.exploration_fraction <= 1:
            raise ValueError("rl.exploration_fraction must lie in (0, 1]")


class QNetwork(nn.Module):
    def __init__(self, observation_size: int, action_encodings, hidden_sizes):
        super().__init__()
        self.register_buffer("action_encodings", torch.as_tensor(action_encodings, dtype=torch.float32))
        width = hidden_sizes[-1]
        self.state = state_tower(observation_size, hidden_sizes)
        self.value = nn.Linear(width, 1)
        self.action = nn.Sequential(nn.Linear(self.action_encodings.size(1), width), nn.ReLU())
        self.state_projection = nn.Linear(width, width)
        self.action_projection = nn.Linear(width, width, bias=False)
        self.advantage = nn.Linear(width, 1, bias=False)

    def forward(self, observations):
        states = self.state(observations)
        actions = self.action(self.action_encodings)
        joint = self.state_projection(states)[:, None, :] + self.action_projection(actions)[None, :, :]
        raw = self.advantage(torch.relu(joint)).squeeze(-1)
        return self.value(states) + (raw - raw.mean(dim=1, keepdim=True))


class DQNAgent(ReplayAgent):
    def __init__(self, observation_size: int, action_encodings, config: DQNConfig, *, episode_steps: int):
        super().__init__(config, episode_steps)
        learning_steps = self.total_steps - self.learning_starts
        self.epsilon_decay_steps = (config.epsilon_decay_steps if config.epsilon_decay_steps is not None
                                    else max(1, math.ceil(learning_steps * config.exploration_fraction)))
        # Network initialization must not consume the forecasting model's RNG.
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(config.seed)
            self.network = QNetwork(observation_size, action_encodings, config.hidden_sizes).to(self.device)
        self.target = deepcopy(self.network).eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate)

    @property
    def epsilon(self):
        fraction = min(max(self.steps - self.learning_starts, 0) / self.epsilon_decay_steps, 1.0)
        return self.config.epsilon_start + fraction * (self.config.epsilon_end - self.config.epsilon_start)

    @torch.no_grad()
    def _td_targets(self, next_observations, rewards, terminals):
        next_actions = self.network(next_observations).argmax(dim=1, keepdim=True)
        future_values = self.target(next_observations).gather(1, next_actions).squeeze(1)
        return rewards + self.config.gamma * (1 - terminals) * future_values

    def _td_values(self, observations, actions, rewards, next_observations, terminals):
        targets = self._td_targets(next_observations, rewards, terminals)
        values = self.network(observations).gather(1, actions[:, None]).squeeze(1)
        return values, targets

    def _learn(self, *batch):
        values, targets = self._td_values(*batch)
        loss = nn.functional.smooth_l1_loss(values, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite DQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        return float(loss.detach().cpu())
