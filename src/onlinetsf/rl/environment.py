"""Historical online rollouts with an independent, fixed Frozen reference."""

import copy
from dataclasses import dataclass

import numpy as np

from ..decision.actions import UpdateAction
from ..decision.rollout import advance, restore_rng, rng_state, step_dataset


@dataclass(frozen=True)
class ForecastStep:
    origin: int
    observation: np.ndarray
    action: int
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
        self._frozen_maes = None
        self.last_executor = None

    @property
    def frozen_maes(self):
        if self._frozen_maes is None:
            frozen = copy.deepcopy(self.source)
            frozen.record_events = frozen.track_metrics = False
            frozen.method.return_loss = False
            self._frozen_maes, _ = advance(
                frozen, self.dataset, self.start, self.stop, UpdateAction(), self.random_state,
                terminal=self.stop if self.terminal else None)
        return self._frozen_maes

    def rollout(self, policy):
        reference = self.frozen_maes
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
            yield ForecastStep(origin, policy.observation.copy(), policy.action_index,
                               mae, float(reference[offset] - mae))
