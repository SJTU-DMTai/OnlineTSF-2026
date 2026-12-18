"""Shared replay, optimization schedule and diagnostics for off-policy learners."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from ..decision.actions import positive_integer
from .action_space import DEFAULT_LR_SCALES, validate_lr_scales


@dataclass(frozen=True)
class RLConfig:
    episodes: int = 20
    hidden_sizes: tuple[int, ...] = (128, 64)
    learning_rate: float = 0.0001
    lr_scales: tuple[float, ...] = DEFAULT_LR_SCALES
    gamma: float = 0.97
    buffer_size: int | None = None
    batch_size: int = 64
    learning_starts: int | None = None
    train_every: int = 4
    tau: float = 0.005
    # Optional interval for hard copies and TD snapshots. Polyak runs every update.
    target_update_every: int | None = None
    max_grad_norm: float = 1.0
    validation_fraction: float = 0.2
    seed: int = 0
    device: str = "cpu"
    fsnet_memory_always_on: bool = False

    def __post_init__(self):
        validate_lr_scales(self.lr_scales)
        for name in ("episodes", "batch_size", "train_every"):
            positive_integer(getattr(self, name), f"rl.{name}")
        for name in ("buffer_size", "target_update_every"):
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
        for name in ("learning_rate", "gamma", "tau", "max_grad_norm", "validation_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"rl.{name} must be finite")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError("learning_rate and max_grad_norm must be positive")
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("require gamma in [0, 1] and tau in (0, 1]")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("rl.validation_fraction must lie in [0, 1)")
        if self.buffer_size is not None and self.buffer_size < self.batch_size:
            raise ValueError("rl.buffer_size must be at least batch_size")
        if torch.device(self.device).type not in {"cpu", "cuda"}:
            raise ValueError("rl.device must be cpu or cuda")


def state_tower(observation_size, hidden_sizes):
    layers = []
    size = observation_size
    for width in hidden_sizes:
        layers.extend((nn.Linear(size, width), nn.ReLU()))
        size = width
    return nn.Sequential(*layers)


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
        if isinstance(action, np.ndarray):
            action = action.copy()
        row = (np.array(observation, dtype=np.float32, copy=True), action, float(reward),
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


class ReplayAgent:
    """One step is a transition between two observed forecast origins."""

    def __init__(self, config: RLConfig, episode_steps: int):
        positive_integer(episode_steps, "episode_steps")
        self.config = config
        self.total_steps = config.episodes * episode_steps
        warmup_steps = episode_steps if config.learning_starts is None else config.learning_starts
        self.learning_starts = max(warmup_steps, config.batch_size - 1)
        capacity = max(config.batch_size, 8 * episode_steps) if config.buffer_size is None else config.buffer_size
        if self.learning_starts >= self.total_steps:
            raise ValueError("rl.learning_starts must leave transitions for learning")
        # A learner update must actually fit within the requested budget.
        first_update = max(config.batch_size, self.learning_starts + 1)
        first_update = math.ceil(first_update / config.train_every) * config.train_every
        if first_update > self.total_steps:
            raise ValueError("training budget is too short for batch_size, learning_starts and train_every")
        self.device = torch.device(config.device)
        self.buffer = ReplayBuffer(capacity, config.seed)
        self.steps = self.updates = 0
        self.td_debug_writer = None
        self._td_debug_batch = None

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
    def _write_td_debug(self, phase):
        if self._td_debug_batch is None:
            size = len(self.buffer)
            indices = np.linspace(0, size - 1, min(64, size), dtype=int)
            self._td_debug_batch = tuple(torch.as_tensor(array, device=self.device)
                                         for array in self.buffer.batch_at(indices))
        values, targets = self._td_values(*self._td_debug_batch)
        self.td_debug_writer.writerows(
            (self.updates, phase, index, value, target)
            for index, (value, target) in enumerate(zip(values.tolist(), targets.tolist())))

    def update(self):
        if self.td_debug_writer is not None and self.updates == 0:
            self._write_td_debug("initial")
        batch = tuple(torch.as_tensor(array, device=self.device)
                      for array in self.buffer.sample(self.config.batch_size))
        loss = self._learn(*batch)
        self.updates += 1
        interval = self.config.target_update_every
        if self.config.tau == 1 and self.updates % (interval or 1):
            return loss
        debug = self.td_debug_writer is not None and (self.updates == 1 or self.updates % (interval or 500) == 0)
        if debug:
            self._write_td_debug("before_sync")
        with torch.no_grad():
            for target, online in zip(self.target.parameters(), self.network.parameters(), strict=True):
                target.lerp_(online, self.config.tau)
        if debug:
            self._write_td_debug("after_sync")
        return loss
