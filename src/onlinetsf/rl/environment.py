"""Historical online rollouts with independent Native and Frozen references."""

import copy
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..decision.actions import UpdateAction
from ..decision.rollout import advance, restore_rng, rng_state, step_dataset


@dataclass(frozen=True)
class ForecastStep:
    origin: int
    observation: np.ndarray
    action: int | np.ndarray
    mae: float
    reward: float


class OnlineEnvironment:
    """Own each rollout's model state and RNG; score only its legal target windows."""

    def __init__(self, source, dataset, start: int, stop: int, random_state, *, terminal: bool = False):
        if not 0 <= start < stop <= len(dataset):
            raise ValueError("RL environment needs a nonempty forecast interval")
        if source._last_index not in (None, start - 1):
            raise ValueError("RL source snapshot must immediately precede the interval")
        self.source, self.dataset = source, dataset
        self.start, self.stop = start, stop
        self.random_state = random_state
        self.terminal = terminal
        self.last_executor = None

    def _reference(self, action):
        executor = copy.deepcopy(self.source)
        executor.record_events = executor.track_metrics = False
        executor.method.return_loss = False
        errors, _ = advance(executor, self.dataset, self.start, self.stop, action, self.random_state,
                            terminal=self.stop if self.terminal else None)
        return errors

    @cached_property
    def native_maes(self):
        return self._reference(self.source.method.capabilities.native_action())

    @cached_property
    def frozen_maes(self):
        return self._reference(UpdateAction())

    def rollout(self, policy):
        reference = self.native_maes
        executor = copy.deepcopy(self.source)
        executor.record_events = executor.track_metrics = False
        executor.method.return_loss = False
        executor.method.policy = policy
        self.last_executor = executor
        local_rng = self.random_state
        for offset, origin in enumerate(range(self.start, self.stop)):
            caller_rng = rng_state()
            restore_rng(local_rng)
            try:
                result = step_dataset(executor, self.dataset, origin,
                                      final=self.terminal and origin == self.stop - 1)
                local_rng = rng_state()
            finally:
                restore_rng(caller_rng)
            prediction = result.emission.prediction.double()
            error = prediction - self.dataset[origin][1].double()
            mae = float(error.abs().mean())
            if not np.isfinite(mae):
                raise FloatingPointError(f"nonfinite RL prediction at {origin}")
            executor._events.clear()
            yield ForecastStep(origin, policy.observation.copy(), policy.replay_action,
                               mae, float(reference[offset] - mae))
