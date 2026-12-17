"""Causal observations, update history and portable inference artifacts."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..decision.capabilities import UpdateCapabilities, UpdateUnit
from ..decision.catalog import ActionCatalog
from .action_space import decode_action
from .dqn import QNetwork
from .sac import HybridActor, TwinCritic


REWARD = "independent_native_mae_minus_policy_mae"
DURATION_LIMIT = 1024


class StateEncoder:
    """Causal state features and log-scaled durations capped at 1024 steps."""

    def __init__(self, catalog: ActionCatalog, feature_names: list[str], *, group_rate_directions=False):
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("state feature names must be unique")
        self.catalog = catalog
        self.feature_names = list(feature_names)
        self.units = [unit.name for unit in catalog.capabilities.units]
        self.names = ([*feature_names, "previous_action_steps"]
                      + [f"disabled_steps_{name}" for name in self.units])
        self.last_index = None
        self.group_rate_directions = group_rate_directions
        self.last_action_key = None
        self.action_steps = 0
        self.disabled_steps = dict.fromkeys(self.units, 0)

    def encode(self, state):
        if self.last_index is not None and state.index != self.last_index + 1:
            raise ValueError("RL state history requires consecutive forecast origins")
        action = state.previous_action
        action_key = action
        if action is not None and self.group_rate_directions:
            directions = frozenset((name, np.sign(scale - 1.0))
                                   for name, scale in action.learning_rate_scales.items() if scale != 1.0)
            action_key = action.units, directions
        if action is None:
            self.action_steps = 0
        else:
            self.action_steps = self.action_steps + 1 if action_key == self.last_action_key else 1
        active = action.units if action is not None else frozenset()
        for unit in self.units:
            self.disabled_steps[unit] = 0 if action is None or unit in active else self.disabled_steps[unit] + 1
        raw = np.asarray([state.features[name] for name in self.feature_names], dtype=float)
        values = np.where(np.isfinite(raw), raw, 0.0)
        # A fixed transform is identical during learning and deployment and needs
        # no statistics fitted on validation or test observations.
        values = np.sign(values) * np.log1p(np.abs(values))
        values = 5.0 * np.tanh(values / 5.0)
        durations = [self.action_steps, *[self.disabled_steps[unit] for unit in self.units]]
        history = np.log1p(np.minimum(durations, DURATION_LIMIT)) / np.log1p(DURATION_LIMIT)
        self.last_index, self.last_action_key = state.index, action_key
        return np.asarray([*values, *history], dtype=np.float32)


class RLPolicy:
    """One fresh causal history per trajectory, with portable inference weights."""

    def __init__(self, network, catalog, feature_names, hidden_sizes):
        self.network = network
        self.catalog = catalog
        self.feature_names = list(feature_names)
        self.hidden_sizes = tuple(hidden_sizes)
        self.encoder = StateEncoder(catalog, feature_names, group_rate_directions=self.algorithm == "sac")
        self.device = next(network.parameters()).device

    @torch.no_grad()
    def __call__(self, state):
        if state.capabilities != self.catalog.capabilities:
            raise ValueError("policy and forecasting update capabilities differ")
        self.observation = self.encoder.encode(state)
        inputs = torch.as_tensor(self.observation[None, :], device=self.device)
        action = self._select(inputs)
        self.last_selection["features"] = dict(zip(self.encoder.names, self.observation.tolist()))
        return action

    def save(self, path: Path, *, metadata: dict):
        path = Path(path)
        record = {
            "schema_version": 3, "algorithm": self.algorithm, "reward": REWARD,
            "catalog": self.catalog.to_dict(),
            "capabilities": [asdict(unit) for unit in self.catalog.capabilities.units],
            "feature_names": self.feature_names, "observation_names": self.encoder.names,
            "hidden_sizes": list(self.hidden_sizes),
            "state_dict": {name: value.detach().cpu() for name, value in self.network.state_dict().items()},
            "metadata": metadata,
        }
        if self.algorithm == "dqn":
            record["action_space_mode"] = self.action_space_mode
        else:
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
        if record["schema_version"] != 3 or record["reward"] != REWARD:
            raise ValueError("unsupported RL model artifact")
        algorithm = record["algorithm"]
        if cls is not RLPolicy and algorithm != cls.algorithm:
            raise ValueError("saved policy algorithm differs from the requested algorithm")
        capabilities = UpdateCapabilities(tuple(UpdateUnit(**unit) for unit in record["capabilities"]))
        catalog = ActionCatalog.from_dict(record["catalog"], capabilities)
        features = record["feature_names"]
        encoder = StateEncoder(catalog, features)
        if encoder.names != record["observation_names"]:
            raise ValueError("saved observation schema differs from this implementation")
        width, hidden = len(encoder.names), record["hidden_sizes"]
        with torch.random.fork_rng(devices=[]):
            if algorithm == "dqn":
                encodings = record["state_dict"]["action_encodings"]
                if encodings.shape != (len(catalog.ids), len(catalog.encoding_names)):
                    raise ValueError("action encodings differ from the saved catalog")
                network = QNetwork(width, encodings, hidden)
            elif algorithm == "sac":
                network = HybridActor(width, capabilities, hidden, lr_scales=record["lr_bounds"])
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
        names = [name for name in self.encoder.units if name in action.units]
        self.last_selection = {"action_id": "+".join(names) or "frozen",
                               "score_kind": "soft_discounted_native_mae_gain"}
        if self.deterministic:
            q1, q2 = self.critics(inputs, encoded)
            if not torch.isfinite(torch.stack((q1, q2))).all():
                raise FloatingPointError("nonfinite SAC action values")
            self.last_selection["q_value"] = torch.minimum(q1, q2).item()
        return action
