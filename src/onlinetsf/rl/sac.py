"""Hybrid SAC with hard gates and conditional, bounded log learning rates."""

from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..decision.capabilities import UpdateCapabilities
from .action_space import DEFAULT_LR_SCALES, FSNET_MEMORIES
from .common import RLConfig, ReplayAgent, state_tower


LOG_ALPHA_MIN, LOG_ALPHA_MAX = -10.0, 2.0


@dataclass(frozen=True)
class SACConfig(RLConfig):
    target_entropy_d: float | None = None
    target_entropy_c: float | None = None
    smooth_coef: float = 0.0
    init_alpha: float = 0.05
    alpha_learning_rate: float = 0.0003

    def __post_init__(self):
        super().__post_init__()
        if min(self.lr_scales) == max(self.lr_scales):
            raise ValueError("SAC lr_scales must specify distinct lower and upper bounds")
        if not math.exp(LOG_ALPHA_MIN) <= self.init_alpha <= math.exp(LOG_ALPHA_MAX):
            raise ValueError("init_alpha must be between exp(-10) and exp(2)")
        if not math.isfinite(self.alpha_learning_rate) or self.alpha_learning_rate <= 0:
            raise ValueError("alpha_learning_rate must be finite and positive")
        if not math.isfinite(self.smooth_coef) or self.smooth_coef < 0:
            raise ValueError("smooth_coef must be finite and nonnegative")
        for target in (self.target_entropy_d, self.target_entropy_c):
            if target is not None and not math.isfinite(target):
                raise ValueError("target entropies must be finite")


class HybridActor(nn.Module):
    def __init__(self, observation_size: int, capabilities: UpdateCapabilities, hidden_sizes, *,
                 lr_scales=DEFAULT_LR_SCALES, fsnet_memory_always_on=False):
        super().__init__()
        self.lr_bounds = (min(lr_scales), max(lr_scales))
        log_low, log_high = map(math.log, self.lr_bounds)
        self.rate_scale = max(abs(log_low), abs(log_high))
        self.rate_center = (log_low + log_high) / 2
        self.rate_radius = (log_high - log_low) / 2
        self.unit_count = len(capabilities.units)
        self.fsnet_memory_always_on = fsnet_memory_always_on and FSNET_MEMORIES <= capabilities.unit_names
        free = [i for i, unit in enumerate(capabilities.units)
                if not self.fsnet_memory_always_on or unit.name not in FSNET_MEMORIES]
        self.register_buffer("free_indices", torch.tensor(free, dtype=torch.long), persistent=False)
        indices = [i for i, unit in enumerate(capabilities.units) if unit.has_learning_rate]
        self.register_buffer("rate_indices", torch.tensor(indices, dtype=torch.long))
        self.state = state_tower(observation_size, hidden_sizes)
        self.gate = nn.Linear(hidden_sizes[-1], 2 * len(free))
        self.rate = nn.Linear(hidden_sizes[-1], 2 * len(indices)) if indices else None

    def forward(self, observations, *, deterministic=False, generator=None):
        hidden = self.state(observations)
        logits = self.gate(hidden).reshape(-1, self.free_indices.numel(), 2)
        log_probs = logits.log_softmax(dim=-1)
        probs = log_probs.exp()
        enabled = probs[..., 1]
        entropy_d = -(probs * log_probs).sum(dim=(1, 2))
        if deterministic:
            mask = (enabled >= 0.5).to(hidden.dtype)
        else:
            # Straight-through Gumbel-Softmax with a dedicated learner RNG.
            gumbel = -torch.empty_like(logits).exponential_(generator=generator).clamp_min(1e-20).log()
            soft = (logits + gumbel).softmax(dim=-1)[..., 1]
            mask = (soft >= 0.5).to(hidden.dtype) + (soft - soft.detach())
        if self.fsnet_memory_always_on:
            # Fixed gates contribute no entropy. Replay and critics see the full action.
            full = hidden.new_ones((len(hidden), self.unit_count))
            mask = full.index_copy(1, self.free_indices, mask)
            enabled = full.index_copy(1, self.free_indices, enabled)
        if self.rate is None:
            return mask, entropy_d, torch.zeros_like(entropy_d), enabled

        mean, log_std = self.rate(hidden).chunk(2, dim=-1)
        log_std = log_std.clamp(-5, 2)
        if deterministic:
            noise = torch.zeros_like(mean)
        else:
            noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        u = mean + log_std.exp() * noise
        # Density is in tanh coordinates. Use a stable log-Jacobian near saturation.
        log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        log_prob -= 2 * (math.log(2) - u - F.softplus(-2 * u))
        p_rate = enabled.index_select(1, self.rate_indices)
        log_prob_c = (p_rate.detach() * log_prob).sum(dim=1)

        normalized = (self.rate_center + self.rate_radius * u.tanh()) / self.rate_scale
        action = torch.cat((mask, mask.index_select(1, self.rate_indices) * normalized), dim=1)
        # Smooth the distribution's decisions, excluding independent sampling noise.
        expected_rates = p_rate * (self.rate_center + self.rate_radius * mean.tanh()) / self.rate_scale
        expected = torch.cat((enabled, expected_rates), dim=1)
        return action, entropy_d, log_prob_c, expected


class Critic(nn.Module):
    def __init__(self, observation_size, action_size, hidden_sizes):
        super().__init__()
        layers = []
        width = observation_size + action_size
        for size in hidden_sizes:
            layers.extend((nn.Linear(width, size), nn.ReLU()))
            width = size
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, state, action):
        return self.mlp(torch.cat((state, action), dim=1)).squeeze(1)


class TwinCritic(nn.Module):
    def __init__(self, observation_size, action_size, hidden_sizes):
        super().__init__()
        self.q1 = Critic(observation_size, action_size, hidden_sizes)
        self.q2 = Critic(observation_size, action_size, hidden_sizes)

    def forward(self, state, action):
        return self.q1(state, action), self.q2(state, action)


class HybridSACAgent(ReplayAgent):
    def __init__(self, observation_size, capabilities, config: SACConfig, *, episode_steps):
        super().__init__(config, episode_steps)
        groups = len(capabilities.units)
        rates = sum(unit.has_learning_rate for unit in capabilities.units)
        with torch.random.fork_rng():
            torch.manual_seed(config.seed)
            self.actor = HybridActor(observation_size, capabilities, config.hidden_sizes,
                                     lr_scales=config.lr_scales,
                                     fsnet_memory_always_on=config.fsnet_memory_always_on).to(self.device)
            self.network = TwinCritic(observation_size, groups + rates, config.hidden_sizes).to(self.device)
        self.target = deepcopy(self.network).eval().requires_grad_(False)
        self.generator = torch.Generator(device=self.device).manual_seed(config.seed)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate)
        initial_log_alpha = math.log(config.init_alpha)
        self.log_alpha_d = nn.Parameter(torch.tensor(initial_log_alpha, device=self.device))
        self.log_alpha_c = nn.Parameter(torch.tensor(initial_log_alpha, device=self.device), requires_grad=rates > 0)
        temperatures = [self.log_alpha_d, self.log_alpha_c] if rates else [self.log_alpha_d]
        self.alpha_optimizer = torch.optim.Adam(temperatures, lr=config.alpha_learning_rate)
        self.target_entropy_d = config.target_entropy_d
        if self.target_entropy_d is None:
            self.target_entropy_d = 0.5 * self.actor.free_indices.numel() * math.log(2)
        self.target_entropy_c = -rates if config.target_entropy_c is None else config.target_entropy_c
        self.rate_count = rates

    def _soft_value(self, observations, critics, generator):
        action, entropy_d, log_prob_c, expected = self.actor(observations, generator=generator)
        q1, q2 = critics(observations, action)
        value = (torch.minimum(q1, q2) + self.log_alpha_d.detach().exp() * entropy_d
                 - self.log_alpha_c.detach().exp() * log_prob_c)
        return value, entropy_d, log_prob_c, expected

    @torch.no_grad()
    def _td_targets(self, next_observations, rewards, terminals, generator):
        next_value, _, _, _ = self._soft_value(next_observations, self.target, generator)
        return rewards + self.config.gamma * (1 - terminals) * next_value

    def _td_values(self, observations, actions, rewards, next_observations, terminals):
        # Reuse identical noise on both sides of every diagnostic target update.
        probe = torch.Generator(device=self.device).manual_seed(self.config.seed)
        targets = self._td_targets(next_observations, rewards, terminals, probe)
        q1, q2 = self.network(observations, actions)
        return torch.minimum(q1, q2), targets

    def _learn(self, observations, actions, rewards, next_observations, terminals):
        targets = self._td_targets(next_observations, rewards, terminals, self.generator)
        q1, q2 = self.network(observations, actions)
        critic_loss = F.mse_loss(q1, targets) + F.mse_loss(q2, targets)
        if not torch.isfinite(critic_loss):
            raise FloatingPointError("nonfinite SAC critic loss")
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
        self.critic_optimizer.step()

        self.network.requires_grad_(False)
        try:
            value, entropy_d, log_prob_c, expected = self._soft_value(observations, self.network, self.generator)
            actor_loss = -value.mean()
            if self.config.smooth_coef:
                next_expected = self.actor(next_observations, deterministic=True)[3]
                actor_loss += self.config.smooth_coef * F.mse_loss(expected, next_expected)
            if not torch.isfinite(actor_loss):
                raise FloatingPointError("nonfinite SAC actor loss")
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
            self.actor_optimizer.step()
        finally:
            self.network.requires_grad_(True)

        alpha_loss = self.log_alpha_d * (entropy_d.detach().mean() - self.target_entropy_d)
        if self.rate_count:
            expected_active_rates = expected.detach().index_select(1, self.actor.rate_indices).sum(dim=1)
            effective_target_c = expected_active_rates * (self.target_entropy_c / self.rate_count)
            alpha_loss += self.log_alpha_c * (-log_prob_c.detach() - effective_target_c).mean()
        if not torch.isfinite(alpha_loss):
            raise FloatingPointError("nonfinite SAC temperature loss")
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            self.log_alpha_d.clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX)
            if self.rate_count:
                self.log_alpha_c.clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX)
        return float(critic_loss.detach().cpu())
