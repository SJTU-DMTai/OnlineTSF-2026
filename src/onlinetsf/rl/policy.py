"""Causal multiscale observations and portable inference artifacts."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..decision.capabilities import UpdateCapabilities, UpdateUnit
from ..decision.catalog import ActionCatalog
from ..decision.features import transform_features
from .action_space import decode_action
from .dqn import QNetwork
from .sac import HybridActor, TwinCritic


REWARD = "independent_native_mae_minus_policy_mae"
MODEL_SCHEMA_VERSION = 5


class RLPolicy:
    """Use the same concept and adaptation signals as supervised policies."""

    def __init__(self, network, catalog, feature_names, hidden_sizes):
        self.network = network
        self.catalog = catalog
        self.feature_names = list(feature_names)
        self.missing_values = np.array([1. if name == "relative_mae" else 0. for name in feature_names])
        self.hidden_sizes = tuple(hidden_sizes)
        self.device = next(network.parameters()).device

    @torch.no_grad()
    def __call__(self, state):
        if state.capabilities != self.catalog.capabilities:
            raise ValueError("policy and forecasting update capabilities differ")
        raw = np.asarray([state.features[name] for name in self.feature_names], dtype=float)
        # A missing relative MAE denotes no evidence of a change from baseline.
        values = np.where(np.isfinite(raw), raw, self.missing_values)
        self.observation = np.clip(transform_features(values), -5., 5.).astype(np.float32)
        inputs = torch.as_tensor(self.observation[None, :], device=self.device)
        action = self._select(inputs)
        self.last_selection["features"] = dict(state.features)
        return action

    def save(self, path: Path, *, metadata: dict):
        path = Path(path)
        record = {
            "schema_version": MODEL_SCHEMA_VERSION, "algorithm": self.algorithm, "reward": REWARD,
            "catalog": self.catalog.to_dict(),
            "capabilities": [asdict(unit) for unit in self.catalog.capabilities.units],
            "feature_names": self.feature_names,
            "hidden_sizes": list(self.hidden_sizes),
            "state_dict": {name: value.detach().cpu() for name, value in self.network.state_dict().items()},
            "metadata": metadata,
        }
        if self.algorithm == "dqn":
            record["action_space_mode"] = self.action_space_mode
        else:
            record["fsnet_memory_always_on"] = self.network.fsnet_memory_always_on
            record["lr_bounds"] = list(self.network.lr_bounds)
            record["critics"] = {name: value.detach().cpu() for name, value in self.critics.state_dict().items()}
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            torch.save(record, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, *, device: str = "cpu"):
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["schema_version"] != MODEL_SCHEMA_VERSION or record["reward"] != REWARD:
            raise ValueError("unsupported RL model artifact")
        algorithm = record["algorithm"]
        if cls is not RLPolicy and algorithm != cls.algorithm:
            raise ValueError("saved policy algorithm differs from the requested algorithm")
        capabilities = UpdateCapabilities(tuple(UpdateUnit(**unit) for unit in record["capabilities"]))
        catalog = ActionCatalog.from_dict(record["catalog"], capabilities)
        features = record["feature_names"]
        width, hidden = len(features), record["hidden_sizes"]
        with torch.random.fork_rng(devices=[]):
            if algorithm == "dqn":
                encodings = record["state_dict"]["action_encodings"]
                if encodings.shape != (len(catalog.ids), len(catalog.encoding_names)):
                    raise ValueError("action encodings differ from the saved catalog")
                network = QNetwork(width, encodings, hidden)
            elif algorithm == "sac":
                network = HybridActor(width, capabilities, hidden, lr_scales=record["lr_bounds"],
                                      fsnet_memory_always_on=record.get("fsnet_memory_always_on", False))
                critics = TwinCritic(width, len(catalog.encoding_names), hidden)
                critics.load_state_dict(record["critics"])
            else:
                raise ValueError("unknown saved RL algorithm")
        network.load_state_dict(record["state_dict"])
        network.to(device).eval()
        if algorithm == "dqn":
            return DQNPolicy(network, catalog, features, hidden_sizes=hidden,
                             action_space_mode=record["action_space_mode"])
        return HybridSACPolicy(network, critics.to(device).eval(), catalog, features, hidden_sizes=hidden)


class DQNPolicy(RLPolicy):
    algorithm = "dqn"

    def __init__(self, network: QNetwork, catalog: ActionCatalog, feature_names: list[str], *,
                 hidden_sizes=(128, 64), epsilon: float = 0.0, seed: int = 0, action_space_mode="catalog"):
        super().__init__(network, catalog, feature_names, hidden_sizes)
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.action_space_mode = action_space_mode
        self.native_index = catalog.native_indices[0]

    def _select(self, inputs):
        values = self.network(inputs)[0].cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite DQN action values")
        order = np.argsort(-values, kind="stable")
        index = int(order[0])
        if values[self.native_index] == values[index]:
            index = self.native_index
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            index = int(self.rng.integers(len(values)))
        self.replay_action = index
        self.last_selection = {
            "action_id": self.catalog.ids[index], "score_kind": "discounted_native_mae_gain",
            "q_value": float(values[index]), "q_top1": float(values[order[0]]),
            "q_margin": float(values[order[0]] - values[order[1]]) if len(order) > 1 else 0.0,
            "q_mean": float(values.mean()), "q_std": float(values.std()),
            "top_k_q_values": {self.catalog.ids[i]: float(values[i]) for i in order[:5]},
            "epsilon": self.epsilon,
        }
        return self.catalog.actions[index]


class HybridSACPolicy(RLPolicy):
    algorithm = "sac"

    def __init__(self, actor: HybridActor, critics: TwinCritic, catalog: ActionCatalog, feature_names, *,
                 hidden_sizes=(128, 64), deterministic=True, seed=0):
        super().__init__(actor, catalog, feature_names, hidden_sizes)
        self.critics = critics
        self.deterministic = deterministic
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    def _select(self, inputs):
        encoded, _, _, expected = self.network(inputs, deterministic=self.deterministic, generator=self.generator)
        if not torch.isfinite(torch.cat((encoded, expected), dim=1)).all():
            raise FloatingPointError("nonfinite SAC action")
        self.replay_action = encoded[0].cpu().numpy().copy()
        action = decode_action(self.catalog.capabilities, self.replay_action, self.network.lr_bounds)
        # Aggregate continuous configurations by enabled units. The controller
        # also records each exact per-unit multiplier in decisions.jsonl.
        names = [unit.name for unit in self.catalog.capabilities.units if unit.name in action.units]
        self.last_selection = {"action_id": "+".join(names) or "frozen",
                               "score_kind": "soft_discounted_native_mae_gain"}
        if self.deterministic:
            q1, q2 = self.critics(inputs, encoded)
            if not torch.isfinite(torch.stack((q1, q2))).all():
                raise FloatingPointError("nonfinite SAC action values")
            self.last_selection["q_value"] = torch.minimum(q1, q2).item()
        return action
