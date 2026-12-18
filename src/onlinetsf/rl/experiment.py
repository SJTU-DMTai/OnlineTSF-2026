"""Train on historical streams, select on validation, and test saved RL policies."""

import copy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..decision.actions import UpdateAction
from ..decision.catalog import ActionCatalog
from ..decision.preparation import load_interval, save_json
from ..decision.rollout import advance, restore_rng, rng_state
from .action_space import FSNET_MEMORIES, build_grid, encode_actions, with_fsnet_memories
from .common import RLConfig, ReplayAgent
from .dqn import DQNAgent, DQNConfig
from .environment import OnlineEnvironment
from .policy import REWARD, DQNPolicy, HybridSACPolicy, RLPolicy
from .sac import HybridSACAgent, SACConfig


def run_episode(environment: OnlineEnvironment, policy: RLPolicy, agent: ReplayAgent | None = None, *,
                episode: int = 1, reward_writer: csv.DictWriter | None = None, validation_writer=None):
    """Score all origins. Only adjacent, real observations form replay transitions."""
    previous = None
    errors, rewards, losses = [], [], []
    cumulative_reward = 0.0
    for episode_step, step in enumerate(environment.rollout(policy), 1):
        cumulative_reward += step.reward
        if reward_writer is not None:
            reward_writer.writerow({
                "episode": episode, "episode_step": episode_step,
                "environment_step": (episode - 1) * (environment.stop - environment.start) + episode_step,
                "origin": step.origin,
                "raw_target_start_row": step.origin + environment.dataset.context_length,
                "action_index": step.action if policy.algorithm == "dqn" else None,
                "action_id": policy.last_selection["action_id"],
                "action_encoding": json.dumps(step.action.tolist()) if policy.algorithm == "sac" else None,
                "epsilon": policy.last_selection.get("epsilon"),
                "native_mae": float(environment.native_maes[episode_step - 1]),
                "frozen_mae": float(environment.frozen_maes[episode_step - 1]),
                "policy_mae": step.mae, "reward": step.reward,
                "cumulative_reward": cumulative_reward,
            })
        if validation_writer is not None:
            validation_writer.writerow((episode, step.origin, policy.last_selection["q_value"], step.reward))
        if agent is not None and previous is not None:
            loss = agent.observe(previous.observation, previous.action, previous.reward, step.observation, False)
            if loss is not None:
                losses.append(loss)
        previous = step
        errors.append(step.mae)
        rewards.append(step.reward)
        if agent is not None and policy.algorithm == "dqn":
            policy.epsilon = agent.epsilon
    return {"mae": float(np.mean(errors)), "mean_reward": float(np.mean(rewards)),
            "total_reward": float(np.sum(rewards)),
            "loss": float(np.mean(losses)) if losses else None}


def episode_policy(agent, catalog, feature_names, *, episode=None):
    config = agent.config
    seed = config.seed + (episode or 0)
    if isinstance(agent, DQNAgent):
        return DQNPolicy(agent.network, catalog, feature_names, hidden_sizes=config.hidden_sizes,
                         action_space_mode=config.action_space_mode, seed=seed,
                         epsilon=agent.epsilon if episode is not None else 0.0)
    return HybridSACPolicy(agent.actor, agent.network, catalog, feature_names, hidden_sizes=config.hidden_sizes,
                           deterministic=episode is None, seed=seed)


def train_rl(data_directory: Path, output: Path, options: dict | None = None):
    data_directory, output = Path(data_directory), Path(output)
    prepared = json.loads((data_directory / "manifest.json").read_text(encoding="utf-8"))
    settings = dict(prepared["config"].get("rl", {}))
    algorithm = (options or {}).get("algorithm", settings.get("algorithm", "dqn"))
    if algorithm not in ("dqn", "sac"):
        raise ValueError("rl.algorithm must be dqn or sac")
    config_type = DQNConfig if algorithm == "dqn" else SACConfig
    settings.update(options or {})
    settings.pop("algorithm", None)
    # Allow a single experiment YAML to switch between learners.
    other_type = SACConfig if algorithm == "dqn" else DQNConfig
    for key in other_type.__dataclass_fields__.keys() - RLConfig.__dataclass_fields__.keys():
        settings.pop(key, None)
    unknown = settings.keys() - config_type.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"unknown RL options: {sorted(unknown)}")
    config = config_type(**settings)
    torch.set_num_threads(prepared["config"].get("threads", 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    horizon = prepared["config"]["data"]["horizon"]
    offline_end, history_end = prepared["offline_end"], prepared["train_end"]
    validation_start = history_end
    if config.validation_fraction > 0:
        validation_start -= max(1, int((history_end - offline_end) * config.validation_fraction))
        if history_end - validation_start < horizon:
            raise ValueError("RL validation interval needs a complete forecast window")
    if validation_start - offline_end <= horizon:
        raise ValueError("RL training interval needs at least two complete forecast windows")
    _, source, dataset, start, stop, state = load_interval(data_directory, split="history",
                                                         end_row=validation_start)
    # The first policy decision already sees feedback due at that origin.
    features = source.method.features
    delay = source.feedback_delay
    first_delay = delay if isinstance(delay, int) else delay[0]
    warmup = max(horizon + features.errors.maxlen, first_delay + features.residual_window) - 1
    # Short streams still need two origins to form a real transition.
    if stop - start < warmup + 2:
        warmup = 0
    if warmup:
        _, state = advance(source, dataset, start, start + warmup,
                           source.method.capabilities.native_action(), state)
        start += warmup
    catalog = ActionCatalog.from_dict(prepared["catalog"], source.method.capabilities)
    if algorithm == "dqn" and config.action_space_mode == "grid":
        catalog = build_grid(catalog.method, catalog.capabilities, config.lr_scales)
    if catalog.method == "fsnet" and config.fsnet_memory_always_on:
        catalog = with_fsnet_memories(catalog)
    feature_names = prepared["feature_names"]
    episode_steps = stop - start - 1
    if algorithm == "dqn":
        encodings = encode_actions(catalog, config.lr_scales)
        agent = DQNAgent(len(feature_names), encodings, config, episode_steps=episode_steps)
    else:
        agent = HybridSACAgent(len(feature_names), catalog.capabilities, config, episode_steps=episode_steps)
    training = OnlineEnvironment(source, dataset, start, stop, state)
    validation = None
    val_start = val_stop = None
    if config.validation_fraction > 0:
        _, validation_source, _, val_start, val_stop, val_rng = load_interval(
            data_directory, split="history", start_row=validation_start)
        validation = OnlineEnvironment(validation_source, dataset, val_start, val_stop, val_rng)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "training", "kind": algorithm, "reward": REWARD,
        "prepared_data": str(data_directory.resolve()),
        "prepared_sha256": hashlib.sha256((data_directory / "manifest.json").read_bytes()).hexdigest(),
        "config": asdict(config), "catalog": catalog.to_dict(), "feature_names": feature_names,
        "observation_names": feature_names, "model_file": "model.pt",
        "train_rewards_file": "train_rewards.csv",
        "td_debug_file": "td_debug.csv",
        "validation_steps_file": "validation_steps.csv",
        "reward_metric_scale": "offline-standardized MAE",
        "train_target_rows": [offline_end + warmup, validation_start],
        "validation_target_rows": [validation_start, history_end] if validation is not None else None,
        "train_origins": [start, stop],
        "validation_origins": [val_start, val_stop] if validation is not None else None,
        "selection": "best_validation_mae" if validation is not None else "final_episode",
        "selected_episode": None, "best_episode": None, "best_validation_mae": None,
        "training_schedule": {
            "native_warmup_origins": warmup,
            "episode_steps": episode_steps, "origins_per_episode": stop - start, "total_steps": agent.total_steps,
            "buffer_size": agent.buffer.capacity, "learning_starts": agent.learning_starts,
        },
        "reward_scoring": "full historical labels, only inside training target rows",
        "forecast_feedback": "native causal arrival schedule",
    }
    if algorithm == "dqn":
        manifest["training_schedule"]["epsilon_decay_steps"] = agent.epsilon_decay_steps
    else:
        manifest.update(target_entropy_d=agent.target_entropy_d, target_entropy_c=agent.target_entropy_c)
    save_json(output / "manifest.json", manifest)
    print(f"{algorithm} native_warmup_origins={warmup} episode_steps={episode_steps} total_steps={agent.total_steps} "
          f"buffer_size={agent.buffer.capacity} learning_starts={agent.learning_starts} "
          f"selection={manifest['selection']}", flush=True)
    best = np.inf
    try:
        with (
            (output / "episodes.csv").open("w", encoding="utf-8", newline="") as handle,
            (output / "train_rewards.csv").open("w", encoding="utf-8", newline="", buffering=1) as reward_handle,
            (output / "td_debug.csv").open("w", encoding="utf-8", newline="") as td_handle,
            (output / "validation_steps.csv").open("w", encoding="utf-8", newline="") as validation_handle,
        ):
            reward_writer = csv.DictWriter(reward_handle, fieldnames=[
                "episode", "episode_step", "environment_step", "origin", "raw_target_start_row",
                "action_index", "action_id", "action_encoding", "epsilon", "native_mae", "frozen_mae", "policy_mae", "reward",
                "cumulative_reward"])
            reward_writer.writeheader()
            agent.td_debug_writer = csv.writer(td_handle)
            agent.td_debug_writer.writerow(["updates", "phase", "sample_index", "q_value", "td_target"])
            validation_writer = csv.writer(validation_handle)
            validation_writer.writerow(["episode", "origin", "q_value", "reward"])
            writer = csv.DictWriter(handle, fieldnames=[
                "episode", "environment_steps", "updates", "epsilon", "train_mae", "train_mean_reward",
                "validation_mae", "validation_mean_reward", "loss", "alpha_d", "alpha_c"])
            writer.writeheader()
            for episode in range(1, config.episodes + 1):
                policy = episode_policy(agent, catalog, feature_names, episode=episode)
                train_metrics = run_episode(training, policy, agent, episode=episode, reward_writer=reward_writer)
                validation_metrics = {"mae": None, "mean_reward": None}
                save_model = validation is None and episode == config.episodes
                if validation is not None and agent.updates > 0:
                    policy = episode_policy(agent, catalog, feature_names)
                    validation_metrics = run_episode(validation, policy, episode=episode,
                                                     validation_writer=validation_writer)
                    if validation_metrics["mae"] < best:
                        best = validation_metrics["mae"]
                        manifest.update(best_episode=episode, best_validation_mae=best)
                        save_model = True
                if save_model:
                    metadata = {"episode": episode, "validation_mae": validation_metrics["mae"],
                                "selection": manifest["selection"], "config": asdict(config),
                                "training_schedule": manifest["training_schedule"],
                                "prepared_sha256": manifest["prepared_sha256"]}
                    policy.save(output / "model.pt", metadata=metadata)
                    manifest["selected_episode"] = episode
                environment_steps = episode * (stop - start)
                row = {"episode": episode, "environment_steps": environment_steps, "updates": agent.updates,
                       "epsilon": agent.epsilon if algorithm == "dqn" else None, "train_mae": train_metrics["mae"],
                       "train_mean_reward": train_metrics["mean_reward"],
                       "validation_mae": validation_metrics["mae"],
                       "validation_mean_reward": validation_metrics["mean_reward"], "loss": train_metrics["loss"]}
                if algorithm == "sac":
                    row.update(alpha_d=agent.log_alpha_d.exp().item(), alpha_c=agent.log_alpha_c.exp().item())
                writer.writerow(row)
                handle.flush()
                td_handle.flush()
                validation_handle.flush()
                manifest.update(completed_episodes=episode, environment_steps=environment_steps,
                                replay_steps=agent.steps, updates=agent.updates)
                save_json(output / "manifest.json", manifest)
                validation_label = "unused" if validation is None else "warmup"
                if validation_metrics["mae"] is not None:
                    validation_label = f"{validation_metrics['mae']:.6f}"
                print(f"episode {episode}/{config.episodes} train_mae={train_metrics['mae']:.6f} "
                      f"validation_mae={validation_label} "
                      f"updates={agent.updates}", flush=True)
        if agent.updates == 0:
            raise ValueError("no learner update occurred; reduce learning_starts, batch_size or train_every")
        manifest.update(status="complete", train_native_mae=float(training.native_maes.mean()),
                        validation_native_mae=float(validation.native_maes.mean()) if validation is not None else None,
                        train_frozen_mae=float(training.frozen_maes.mean()),
                        validation_frozen_mae=float(validation.frozen_maes.mean()) if validation is not None else None)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_json(output / "manifest.json", manifest)
    return manifest


def evaluate_rl(data_directory: Path, model_path: Path, output: Path, *, device: str = "cpu",
                compact_output: bool = False, save_prediction_arrays: bool = True):
    # Reuse the project's normal causal prediction exports and scoring.
    from ..decision.experiment import evaluate_policy

    data_directory, model_path, output = Path(data_directory), Path(model_path), Path(output)
    prepared = json.loads((data_directory / "manifest.json").read_text(encoding="utf-8"))
    torch.set_num_threads(prepared["config"].get("threads", 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    policy = RLPolicy.load(model_path, device=device)
    prepared, source, dataset, start, stop, state = load_interval(data_directory, split="test")
    catalog = ActionCatalog.from_dict(prepared["catalog"], source.method.capabilities)
    if catalog.method != policy.catalog.method or catalog.capabilities != policy.catalog.capabilities:
        raise ValueError("test update capabilities differ from the saved policy")
    if catalog.method == "fsnet" and all(FSNET_MEMORIES <= a.units for a in policy.catalog.actions):
        catalog = with_fsnet_memories(catalog)
    if (policy.algorithm == "dqn" and policy.action_space_mode == "catalog"
            and catalog.to_dict() != policy.catalog.to_dict()):
        raise ValueError("test action catalog differs from the saved DQN model")
    if policy.feature_names != prepared["feature_names"]:
        raise ValueError("test snapshots do not provide the saved policy state features")
    output.mkdir(parents=True, exist_ok=False)
    save_prediction_arrays = save_prediction_arrays and not compact_output
    manifest = {"status": "evaluating", "kind": f"{policy.algorithm}_evaluation", "reward": REWARD,
                "model": str(model_path.resolve()),
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "prepared_data": str(data_directory.resolve()), "start": start, "stop": stop,
                "policy_device": device, "compact_output": compact_output,
                "save_prediction_arrays": save_prediction_arrays}
    save_json(output / "manifest.json", manifest)
    results = []
    caller_rng = rng_state()
    try:
        for name, action in (("native", catalog.actions[catalog.native_indices[0]]),
                             ("frozen", UpdateAction()), (policy.algorithm, policy)):
            executor = copy.deepcopy(source)
            executor.method.policy = action
            restore_rng(state)
            summary = evaluate_policy(
                executor, dataset, start, stop, output / name, name=name,
                target_mean=np.asarray(prepared["target_mean"]),
                target_std=np.asarray(prepared["target_std"]), compact_output=compact_output,
                save_prediction_arrays=save_prediction_arrays)
            results.append(summary)
        native, frozen = results[0]["mae"], results[1]["mae"]
        for summary in results:
            summary["mean_native_mae_gain"] = native - summary["mae"]
            summary["mean_frozen_mae_gain"] = frozen - summary["mae"]
            if policy.algorithm == "dqn":
                summary["action_counts"] = {**dict.fromkeys(policy.catalog.ids, 0), **summary["action_counts"]}
            save_json(output / summary["name"] / "summary.json", summary)
        with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            fields = [key for key, value in results[0].items() if not isinstance(value, (dict, list))]
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        if not compact_output:
            with (
                (output / "native/forecasts.csv").open(encoding="utf-8", newline="") as native_file,
                (output / "frozen/forecasts.csv").open(encoding="utf-8", newline="") as frozen_file,
                (output / policy.algorithm / "forecasts.csv").open(encoding="utf-8", newline="") as selected_file,
                (output / "rewards.csv").open("w", encoding="utf-8", newline="") as handle,
            ):
                writer = csv.writer(handle)
                writer.writerow(["origin", "native_mae", "frozen_mae", f"{policy.algorithm}_mae", "reward"])
                for base, hold, selected in zip(csv.DictReader(native_file), csv.DictReader(frozen_file),
                                                csv.DictReader(selected_file), strict=True):
                    native_mae, mae = float(base["mae"]), float(selected["mae"])
                    writer.writerow([selected["forecast_index"], native_mae, hold["mae"], mae, native_mae - mae])
        manifest.update(status="complete", mean_native_mae_gain=results[-1]["mean_native_mae_gain"], results=results)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        restore_rng(caller_rng)
        save_json(output / "manifest.json", manifest)
    return manifest
