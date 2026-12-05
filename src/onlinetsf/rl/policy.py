"""Causal observations, update history and portable inference artifacts."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..decision.capabilities import UpdateCapabilities, UpdateUnit
from ..decision.catalog import ActionCatalog
from .dqn import QNetwork


class StateEncoder:
    """History counts decisions and enabled opportunities, never inferred SGD steps."""

    def __init__(self, catalog: ActionCatalog, feature_names: list[str]):
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("state feature names must be unique")
        self.catalog = catalog
        self.feature_names = list(feature_names)
        self.units = [unit.name for unit in catalog.capabilities.units]
        self.names = ([*feature_names, *[f"missing_{name}" for name in feature_names]]
                      + catalog.encoding_names + ["previous_action_steps", "arrived_feedback_count"]
                      + [f"disabled_steps_{name}" for name in self.units]
                      + [f"opportunity_count_{name}" for name in self.units])
        self.last_index = None
        self.last_action = None
        self.action_steps = 0
        self.disabled_steps = dict.fromkeys(self.units, 0)

    def encode(self, state):
        if self.last_index is not None and state.index != self.last_index + 1:
            raise ValueError("RL state history requires consecutive forecast origins")
        action = state.previous_action
        if action is None:
            self.action_steps = 0
        else:
            self.action_steps = self.action_steps + 1 if action == self.last_action else 1
        active = action.units if action is not None else frozenset()
        scales = action.learning_rate_scales if action is not None else {}
        for unit in self.units:
            self.disabled_steps[unit] = 0 if action is None or unit in active else self.disabled_steps[unit] + 1
        raw = np.asarray([state.features[name] for name in self.feature_names], dtype=float)
        missing = ~np.isfinite(raw)
        values = np.where(missing, 0.0, raw)
        # A fixed transform is identical during learning and deployment and needs
        # no statistics fitted on validation or test observations.
        values = np.sign(values) * np.log1p(np.abs(values))
        previous_action = ([float(unit in active) for unit in self.units]
                           + [np.log(scales.get(unit.name, 1.0)) if unit.name in active else 0.0
                              for unit in self.catalog.capabilities.units if unit.has_learning_rate])
        history = ([np.log1p(self.action_steps), np.log1p(len(state.feedback))]
                   + [np.log1p(self.disabled_steps[unit]) for unit in self.units]
                   + [np.log1p(state.opportunity_counts.get(unit, 0)) for unit in self.units])
        self.last_index, self.last_action = state.index, action
        return np.asarray([*values, *missing.astype(float), *previous_action, *history], dtype=np.float32)


class DQNPolicy:
    """Called by UpdateController after ingesting arrived feedback, before updates."""

    def __init__(self, network: QNetwork, catalog: ActionCatalog, feature_names: list[str], *,
                 hidden_sizes=(128, 64), epsilon: float = 0.0, seed: int = 0):
        self.network = network
        self.catalog = catalog
        self.feature_names = list(feature_names)
        self.hidden_sizes = tuple(hidden_sizes)
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.encoder = StateEncoder(catalog, feature_names)
        self.observation = None
        self.action_index = None
        self.last_selection = None

    def __call__(self, state):
        if state.capabilities != self.catalog.capabilities:
            raise ValueError("DQN policy and forecasting update capabilities differ")
        self.observation = self.encoder.encode(state)
        device = next(self.network.parameters()).device
        with torch.no_grad():
            values = self.network(torch.as_tensor(self.observation[None, :], device=device))[0].cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite DQN action values")
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            self.action_index = int(self.rng.integers(len(self.catalog.ids)))
        else:
            self.action_index = int(self.catalog.best(values[None, :])[0])
        self.last_selection = {
            "action_id": self.catalog.ids[self.action_index], "score_kind": "discounted_frozen_mae_gain",
            "q_values": dict(zip(self.catalog.ids, values.astype(float).tolist())),
            "epsilon": float(self.epsilon),
            "features": dict(zip(self.encoder.names, self.observation.astype(float).tolist())),
        }
        return self.catalog.actions[self.action_index]

    def save(self, path: Path, *, metadata: dict):
        path = Path(path)
        record = {
            "schema_version": 1, "algorithm": "dqn", "reward": "independent_frozen_mae_minus_policy_mae",
            "catalog": self.catalog.to_dict(),
            "capabilities": [asdict(unit) for unit in self.catalog.capabilities.units],
            "feature_names": self.feature_names, "observation_names": self.encoder.names,
            "hidden_sizes": list(self.hidden_sizes),
            "state_dict": {name: value.detach().cpu() for name, value in self.network.state_dict().items()},
            "metadata": metadata,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            torch.save(record, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, *, device: str = "cpu"):
        record = torch.load(path, map_location="cpu", weights_only=True)
        if (record["schema_version"] != 1 or record["algorithm"] != "dqn"
                or record["reward"] != "independent_frozen_mae_minus_policy_mae"):
            raise ValueError("unsupported RL model artifact")
        capabilities = UpdateCapabilities(tuple(UpdateUnit(**unit) for unit in record["capabilities"]))
        catalog = ActionCatalog.from_dict(record["catalog"], capabilities)
        encoder = StateEncoder(catalog, record["feature_names"])
        if encoder.names != record["observation_names"]:
            raise ValueError("DQN observation schema differs from this implementation")
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            network = QNetwork(len(encoder.names), len(catalog.ids), record["hidden_sizes"])
        network.load_state_dict(record["state_dict"])
        network.to(device).eval()
        return cls(network, catalog, record["feature_names"], hidden_sizes=record["hidden_sizes"])
