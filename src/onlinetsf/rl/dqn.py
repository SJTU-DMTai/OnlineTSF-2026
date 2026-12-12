"""DQN learning independent of forecasting models and stream execution."""

from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from ..decision.actions import positive_integer


@dataclass(frozen=True)
class DQNConfig:
    episodes: int = 20
    hidden_sizes: tuple[int, ...] = (128, 64)
    learning_rate: float = 0.0001
    gamma: float = 0.97
    buffer_size: int | None = None
    batch_size: int = 64
    learning_starts: int | None = None
    train_every: int = 1
    target_update_every: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    exploration_fraction: float = 0.25
    epsilon_decay_steps: int | None = None
    max_grad_norm: float = 1.0
    validation_fraction: float = 0.2
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self):
        for name in ("episodes", "batch_size", "train_every", "target_update_every"):
            positive_integer(getattr(self, name), f"rl.{name}")
        for name in ("buffer_size", "epsilon_decay_steps"):
            value = getattr(self, name)
            if value is not None:
                positive_integer(value, f"rl.{name}")
        for name in ("learning_starts", "seed"):
            value = getattr(self, name)
            if name == "learning_starts" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"rl.{name} must be a nonnegative integer")
        if not self.hidden_sizes:
            raise ValueError("rl.hidden_sizes must contain at least one layer")
        for width in self.hidden_sizes:
            positive_integer(width, "rl.hidden_sizes")
        for name in ("learning_rate", "gamma", "epsilon_start", "epsilon_end",
                     "max_grad_norm", "validation_fraction", "exploration_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"rl.{name} must be finite")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError("learning_rate and max_grad_norm must be positive")
        if not 0 <= self.gamma <= 1:
            raise ValueError("rl.gamma must lie in [0, 1]")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("epsilon must satisfy 0 <= end <= start <= 1")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("rl.validation_fraction must lie in [0, 1)")
        if not 0 < self.exploration_fraction <= 1:
            raise ValueError("rl.exploration_fraction must lie in (0, 1]")
        if self.buffer_size is not None and self.buffer_size < self.batch_size:
            raise ValueError("rl.buffer_size must be at least batch_size")
        if torch.device(self.device).type not in {"cpu", "cuda"}:
            raise ValueError("rl.device must be cpu or cuda")


class QNetwork(nn.Sequential):
    def __init__(self, observation_size: int, action_count: int, hidden_sizes):
        layers = []
        size = observation_size
        for width in hidden_sizes:
            layers.extend((nn.Linear(size, width), nn.ReLU()))
            size = width
        layers.append(nn.Linear(size, action_count))
        super().__init__(*layers)


class ReplayBuffer:
    """Bounded ring buffer with uniform sampling over every stored transition."""

    def __init__(self, capacity: int, seed: int):
        positive_integer(capacity, "capacity")
        self.capacity = capacity
        self.rows = []
        self.position = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def add(self, observation, action, reward, next_observation, terminal):
        row = (np.array(observation, dtype=np.float32, copy=True), int(action), float(reward),
               np.array(next_observation, dtype=np.float32, copy=True), bool(terminal))
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            self.rows[self.position] = row
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int):
        indices = self.rng.integers(len(self.rows), size=batch_size)
        return self.batch_at(indices)

    def batch_at(self, indices):
        observations, actions, rewards, next_observations, terminals = zip(
            *(self.rows[index] for index in indices))
        return (np.stack(observations), np.asarray(actions), np.asarray(rewards, dtype=np.float32),
                np.stack(next_observations), np.asarray(terminals, dtype=np.float32))


class DQNAgent:
    def __init__(self, observation_size: int, action_count: int, config: DQNConfig, *, episode_steps: int):
        positive_integer(episode_steps, "episode_steps")
        self.config = config
        self.total_steps = config.episodes * episode_steps
        warmup_steps = episode_steps if config.learning_starts is None else config.learning_starts
        self.learning_starts = max(warmup_steps, config.batch_size - 1)
        capacity = max(config.batch_size, 2 * episode_steps) if config.buffer_size is None else config.buffer_size
        if self.learning_starts >= self.total_steps:
            raise ValueError("rl.learning_starts must leave transitions for learning")
        # A learner update must actually fit within the requested budget.
        first_update = max(config.batch_size, self.learning_starts + 1)
        first_update = math.ceil(first_update / config.train_every) * config.train_every
        if first_update > self.total_steps:
            raise ValueError("training budget is too short for batch_size, learning_starts and train_every")
        learning_steps = self.total_steps - self.learning_starts
        self.epsilon_decay_steps = (config.epsilon_decay_steps if config.epsilon_decay_steps is not None
                                    else max(1, math.ceil(learning_steps * config.exploration_fraction)))
        self.device = torch.device(config.device)
        # Network initialization must not consume the forecasting model's RNG.
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(config.seed)
            self.network = QNetwork(observation_size, action_count, config.hidden_sizes).to(self.device)
        self.target = deepcopy(self.network).eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate)
        self.buffer = ReplayBuffer(capacity, config.seed)
        self.steps = self.updates = 0
        self.td_debug_writer = None
        self._td_debug_batch = None

    @property
    def epsilon(self):
        fraction = min(max(self.steps - self.learning_starts, 0) / self.epsilon_decay_steps, 1.0)
        return self.config.epsilon_start + fraction * (self.config.epsilon_end - self.config.epsilon_start)

    def observe(self, observation, action, reward, next_observation, terminal):
        if not math.isfinite(reward):
            raise FloatingPointError("nonfinite RL reward")
        self.buffer.add(observation, action, reward, next_observation, terminal)
        self.steps += 1
        if (self.steps <= self.learning_starts or len(self.buffer) < self.config.batch_size
                or self.steps % self.config.train_every):
            return None
        return self.update()

    @torch.no_grad()
    def _td_targets(self, next_observations, rewards, terminals):
        future_values = self.target(next_observations).max(dim=1).values
        return rewards + self.config.gamma * (1 - terminals) * future_values

    @torch.no_grad()
    def _write_td_debug(self, phase):
        if self._td_debug_batch is None:
            # Keep a fixed batch even as replay slots are overwritten.
            size = len(self.buffer)
            indices = np.linspace(0, size - 1, min(64, size), dtype=int)
            self._td_debug_batch = tuple(torch.as_tensor(array, device=self.device)
                                         for array in self.buffer.batch_at(indices))
        observations, actions, rewards, next_observations, terminals = self._td_debug_batch
        values = self.network(observations).gather(1, actions[:, None]).squeeze(1)
        targets = self._td_targets(next_observations, rewards, terminals)
        self.td_debug_writer.writerows(
            (self.updates, phase, index, value, target)
            for index, (value, target) in enumerate(zip(values.tolist(), targets.tolist())))

    def update(self):
        if self.td_debug_writer is not None and self.updates == 0:
            self._write_td_debug("initial")
        observations, actions, rewards, next_observations, terminals = self.buffer.sample(self.config.batch_size)
        observations = torch.as_tensor(observations, device=self.device)
        next_observations = torch.as_tensor(next_observations, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        terminals = torch.as_tensor(terminals, device=self.device)
        targets = self._td_targets(next_observations, rewards, terminals)
        values = self.network(observations).gather(1, actions[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(values, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite DQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_update_every == 0:
            if self.td_debug_writer is not None:
                self._write_td_debug("before_sync")
            self.target.load_state_dict(self.network.state_dict())
            if self.td_debug_writer is not None:
                self._write_td_debug("after_sync")
        return float(loss.detach().cpu())
