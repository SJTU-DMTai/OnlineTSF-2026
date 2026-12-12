"""Train on historical streams, select on validation, and test saved DQN policies."""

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
from ..decision.rollout import restore_rng, rng_state
from .dqn import DQNAgent, DQNConfig
from .environment import OnlineEnvironment
from .policy import DQNPolicy, StateEncoder


def run_episode(environment: OnlineEnvironment, policy: DQNPolicy, agent: DQNAgent | None = None, *,
                episode: int = 1, reward_writer: csv.DictWriter | None = None, validation_writer=None):
    """Close each transition with the next actual pre-update observation.

    The final transition terminates the finite training objective. Intermediate
    learner updates never terminate or reset the forecasting stream.
    """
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
                "action_index": step.action, "action_id": policy.catalog.ids[step.action],
                "epsilon": policy.last_selection["epsilon"],
                "frozen_mae": float(environment.frozen_maes[episode_step - 1]),
                "policy_mae": step.mae, "reward": step.reward,
                "cumulative_reward": cumulative_reward,
            })
        if validation_writer is not None:
            action_id = policy.catalog.ids[step.action]
            validation_writer.writerow((episode, step.origin, policy.last_selection["q_values"][action_id],
                                        step.reward))
        if agent is not None and previous is not None:
            loss = agent.observe(previous.observation, previous.action, previous.reward, step.observation, False)
            if loss is not None:
                losses.append(loss)
        previous = step
        errors.append(step.mae)
        rewards.append(step.reward)
        if agent is not None:
            policy.epsilon = agent.epsilon
    if agent is not None:
        loss = agent.observe(previous.observation, previous.action, previous.reward,
                             np.zeros_like(previous.observation), True)
        if loss is not None:
            losses.append(loss)
    return {"mae": float(np.mean(errors)), "mean_reward": float(np.mean(rewards)),
            "total_reward": float(np.sum(rewards)),
            "loss": float(np.mean(losses)) if losses else None}


def train_dqn(data_directory: Path, output: Path, options: dict | None = None):
    data_directory, output = Path(data_directory), Path(output)
    prepared = json.loads((data_directory / "manifest.json").read_text(encoding="utf-8"))
    settings = dict(prepared["config"].get("rl", {}))
    if options is not None:
        settings.update(options)
    unknown = settings.keys() - DQNConfig.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"unknown RL options: {sorted(unknown)}")
    config = DQNConfig(**settings)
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
    if validation_start - offline_end < horizon:
        raise ValueError("RL training interval needs a complete forecast window")
    _, source, dataset, start, stop, state = load_interval(data_directory, split="history",
                                                         end_row=validation_start)
    catalog = ActionCatalog.from_dict(prepared["catalog"], source.method.capabilities)
    feature_names = prepared["feature_names"]
    encoder = StateEncoder(catalog, feature_names)
    agent = DQNAgent(len(encoder.names), len(catalog.ids), config, episode_steps=stop - start)
    training = OnlineEnvironment(source, dataset, start, stop, state)
    validation = None
    val_start = val_stop = None
    if config.validation_fraction > 0:
        _, validation_source, _, val_start, val_stop, val_rng = load_interval(
            data_directory, split="history", start_row=validation_start)
        validation = OnlineEnvironment(validation_source, dataset, val_start, val_stop, val_rng)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "training", "kind": "dqn", "reward": "independent_frozen_mae_minus_policy_mae",
        "prepared_data": str(data_directory.resolve()),
        "prepared_sha256": hashlib.sha256((data_directory / "manifest.json").read_bytes()).hexdigest(),
        "config": asdict(config), "catalog": catalog.to_dict(), "feature_names": feature_names,
        "observation_names": encoder.names, "model_file": "model.pt",
        "train_rewards_file": "train_rewards.csv",
        "td_debug_file": "td_debug.csv",
        "validation_steps_file": "validation_steps.csv",
        "reward_metric_scale": "offline-standardized MAE",
        "train_target_rows": [offline_end, validation_start],
        "validation_target_rows": [validation_start, history_end] if validation is not None else None,
        "train_origins": [start, stop],
        "validation_origins": [val_start, val_stop] if validation is not None else None,
        "selection": "best_validation_mae" if validation is not None else "final_episode",
        "selected_episode": None, "best_episode": None, "best_validation_mae": None,
        "training_schedule": {
            "episode_steps": stop - start, "total_steps": agent.total_steps,
            "buffer_size": agent.buffer.capacity, "learning_starts": agent.learning_starts,
            "epsilon_decay_steps": agent.epsilon_decay_steps,
        },
        "reward_scoring": "full historical labels, only inside training target rows",
        "forecast_feedback": "native causal arrival schedule",
    }
    save_json(output / "manifest.json", manifest)
    print(f"DQN episode_steps={stop - start} total_steps={agent.total_steps} "
          f"buffer_size={agent.buffer.capacity} learning_starts={agent.learning_starts} "
          f"epsilon_decay_steps={agent.epsilon_decay_steps} selection={manifest['selection']}", flush=True)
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
                "action_index", "action_id", "epsilon", "frozen_mae", "policy_mae", "reward",
                "cumulative_reward"])
            reward_writer.writeheader()
            agent.td_debug_writer = csv.writer(td_handle)
            agent.td_debug_writer.writerow(["updates", "phase", "sample_index", "q_value", "td_target"])
            validation_writer = csv.writer(validation_handle)
            validation_writer.writerow(["episode", "origin", "q_value", "reward"])
            writer = csv.DictWriter(handle, fieldnames=[
                "episode", "environment_steps", "updates", "epsilon", "train_mae", "train_mean_reward",
                "validation_mae", "validation_mean_reward", "loss"])
            writer.writeheader()
            for episode in range(1, config.episodes + 1):
                policy = DQNPolicy(agent.network, catalog, feature_names, hidden_sizes=config.hidden_sizes,
                                   epsilon=agent.epsilon, seed=config.seed + episode)
                train_metrics = run_episode(training, policy, agent, episode=episode, reward_writer=reward_writer)
                validation_metrics = {"mae": None, "mean_reward": None}
                save_model = validation is None and episode == config.episodes
                if validation is not None and agent.updates > 0:
                    policy = DQNPolicy(agent.network, catalog, feature_names, hidden_sizes=config.hidden_sizes)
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
                row = {"episode": episode, "environment_steps": agent.steps, "updates": agent.updates,
                       "epsilon": agent.epsilon, "train_mae": train_metrics["mae"],
                       "train_mean_reward": train_metrics["mean_reward"],
                       "validation_mae": validation_metrics["mae"],
                       "validation_mean_reward": validation_metrics["mean_reward"], "loss": train_metrics["loss"]}
                writer.writerow(row)
                handle.flush()
                td_handle.flush()
                validation_handle.flush()
                manifest.update(completed_episodes=episode, environment_steps=agent.steps, updates=agent.updates)
                save_json(output / "manifest.json", manifest)
                validation_label = "unused" if validation is None else "warmup"
                if validation_metrics["mae"] is not None:
                    validation_label = f"{validation_metrics['mae']:.6f}"
                print(f"episode {episode}/{config.episodes} train_mae={train_metrics['mae']:.6f} "
                      f"validation_mae={validation_label} epsilon={agent.epsilon:.4f} "
                      f"updates={agent.updates}", flush=True)
        if agent.updates == 0:
            raise ValueError("no DQN update occurred; reduce learning_starts, batch_size or train_every")
        manifest.update(status="complete", train_frozen_mae=float(training.frozen_maes.mean()),
                        validation_frozen_mae=float(validation.frozen_maes.mean()) if validation is not None else None)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_json(output / "manifest.json", manifest)
    return manifest


def evaluate_dqn(data_directory: Path, model_path: Path, output: Path, *, device: str = "cpu",
                 compact_output: bool = False):
    # Reuse the project's normal causal prediction exports and scoring.
    from ..decision.experiment import evaluate_policy

    data_directory, model_path, output = Path(data_directory), Path(model_path), Path(output)
    prepared = json.loads((data_directory / "manifest.json").read_text(encoding="utf-8"))
    torch.set_num_threads(prepared["config"].get("threads", 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    policy = DQNPolicy.load(model_path, device=device)
    prepared, source, dataset, start, stop, state = load_interval(data_directory, split="test")
    catalog = ActionCatalog.from_dict(prepared["catalog"], source.method.capabilities)
    if catalog.to_dict() != policy.catalog.to_dict():
        raise ValueError("test action catalog differs from the saved DQN model")
    if set(policy.feature_names) - set(prepared["feature_names"]):
        raise ValueError("test snapshots do not provide the saved DQN state features")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "evaluating", "kind": "dqn_evaluation", "model": str(model_path.resolve()),
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "prepared_data": str(data_directory.resolve()), "start": start, "stop": stop,
                "policy_device": device, "compact_output": compact_output}
    save_json(output / "manifest.json", manifest)
    results = []
    caller_rng = rng_state()
    try:
        for name, action in (("native", catalog.actions[catalog.native_indices[0]]),
                             ("frozen", UpdateAction()), ("dqn", policy)):
            executor = copy.deepcopy(source)
            executor.method.policy = action
            restore_rng(state)
            summary = evaluate_policy(
                executor, dataset, start, stop, output / name, name=name,
                target_mean=np.asarray(prepared["target_mean"]),
                target_std=np.asarray(prepared["target_std"]), compact_output=compact_output)
            results.append(summary)
        frozen = results[1]["mae"]
        for summary in results:
            summary["mean_frozen_mae_gain"] = frozen - summary["mae"]
            summary["action_counts"] = {**dict.fromkeys(catalog.ids, 0), **summary["action_counts"]}
            save_json(output / summary["name"] / "summary.json", summary)
        with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            fields = [key for key, value in results[0].items() if not isinstance(value, (dict, list))]
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        if not compact_output:
            with (output / "frozen/forecasts.csv").open(encoding="utf-8", newline="") as handle:
                frozen_rows = list(csv.DictReader(handle))
            with (output / "dqn/forecasts.csv").open(encoding="utf-8", newline="") as handle:
                policy_rows = list(csv.DictReader(handle))
            with (output / "rewards.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["origin", "frozen_mae", "dqn_mae", "reward"])
                for baseline, selected in zip(frozen_rows, policy_rows, strict=True):
                    frozen_mae, mae = float(baseline["mae"]), float(selected["mae"])
                    writer.writerow([selected["forecast_index"], frozen_mae, mae, frozen_mae - mae])
        manifest.update(status="complete", results=results)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        restore_rng(caller_rng)
        save_json(output / "manifest.json", manifest)
    return manifest
