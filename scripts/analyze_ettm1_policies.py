"""Audit and summarize the December ETTm1 RL and supervised policy experiments."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_decision_shares import test_policies


def audit_forecasts(directory):
    """Recompute standardized metrics from original-scale arrays in bounded chunks."""
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    forecasts = pd.read_csv(directory / "forecasts.csv")
    predictions = np.load(directory / "predictions.npy", mmap_mode="r")
    targets = np.load(directory / "targets.npy", mmap_mode="r")
    if predictions.shape != targets.shape or len(forecasts) != predictions.shape[0]:
        raise ValueError(f"Array length mismatch: {directory}")
    indices = np.arange(summary["test_start"], summary["test_stop"])
    if not np.array_equal(forecasts.forecast_index, indices):
        raise ValueError(f"Nonconsecutive origins: {directory}")
    absolute = squared = count = 0
    max_mae_difference = max_mse_difference = 0.
    std = np.asarray(summary["target_std"])
    for first in range(0, len(forecasts), 2048):
        last = first + 2048
        residuals = (predictions[first:last] - targets[first:last]) / std
        maes = np.abs(residuals).mean(axis=(1, 2))
        mses = (residuals ** 2).mean(axis=(1, 2))
        max_mae_difference = max(max_mae_difference, float(np.max(np.abs(maes - forecasts.mae.iloc[first:last]))))
        max_mse_difference = max(max_mse_difference, float(np.max(np.abs(mses - forecasts.mse.iloc[first:last]))))
        absolute += float(np.abs(residuals).sum())
        squared += float((residuals ** 2).sum())
        count += residuals.size
    if not (np.isclose(absolute / count, summary["mae"], rtol=1e-9, atol=1e-10)
            and np.isclose(squared / count, summary["mse"], rtol=1e-9, atol=1e-10)
            and max_mae_difference < 1e-8 and max_mse_difference < 1e-8):
        raise ValueError(f"Recomputed metrics differ: {directory}")
    return {"directory": str(directory), "forecasts": len(forecasts),
            "recomputed_mae": absolute / count, "recomputed_mse": squared / count,
            "max_origin_mae_difference": max_mae_difference, "max_origin_mse_difference": max_mse_difference}, forecasts


def save_figure(figure, output):
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(output.with_suffix(f".{extension}"), dpi=190, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--rl-run", type=Path, default=root / "runs/ettm1_dqn_3x2_20261205_235857")
    parser.add_argument("--supervised-run", type=Path, default=root / "runs/ettm1_fsnet_full_20261205_211839")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    policies = test_policies(args.rl_run, args.supervised_run)
    rows, audits, quarters, tails = [], [], [], []
    cached = {}
    for policy in policies:
        summary = json.loads((policy["directory"] / "summary.json").read_text(encoding="utf-8"))
        for directory in (policy["directory"], policy["baseline"] / "native", policy["baseline"] / "frozen"):
            key = str(directory)
            if key not in cached:
                audit, forecasts = audit_forecasts(directory)
                audits.append(audit)
                cached[key] = forecasts
        native = json.loads((policy["baseline"] / "native/summary.json").read_text(encoding="utf-8"))
        frozen = json.loads((policy["baseline"] / "frozen/summary.json").read_text(encoding="utf-8"))
        forecasts = cached[str(policy["directory"])]
        baseline = cached[str(policy["baseline"] / "native")]
        row = {"id": policy["id"], "method": policy["method"], "family": policy["family"],
               "label": policy["label"], "directory": str(policy["directory"].resolve()),
               "baseline_directory": str(policy["baseline"].resolve()),
               **{key: summary[key] for key in ("mae", "mse", "online_seconds", "decision_seconds", "update_seconds",
                                                "gradient_steps", "formula_steps", "forecasts", "test_start", "test_stop")},
               "native_mae": native["mae"], "native_mse": native["mse"], "frozen_mae": frozen["mae"],
               "native_seconds": native["online_seconds"], "native_steps": native["gradient_steps"],
               "mae_gain_pct": 100 * (1 - summary["mae"] / native["mae"]),
               "mse_gain_pct": 100 * (1 - summary["mse"] / native["mse"]),
               "frozen_gain_pct": 100 * (1 - summary["mae"] / frozen["mae"]),
               "step_reduction_pct": 100 * (1 - summary["gradient_steps"] / native["gradient_steps"]),
               "runtime_reduction_pct": 100 * (1 - summary["online_seconds"] / native["online_seconds"]),
               "update_reduction_pct": 100 * (1 - summary["update_seconds"] / native["update_seconds"]),
               "decision_ms": 1000 * summary["decision_seconds"] / summary["forecasts"],
               "model_bytes": policy["model"].stat().st_size,
               "point_win_pct": 100 * float(np.mean(forecasts.mae < baseline.mae)),
               "seed": policy["metadata"].get("seed", policy["metadata"].get("config", {}).get("seed"))}
        if policy["family"] == "RL":
            row.update(selected_episode=policy["metadata"]["selected_episode"],
                       validation_mae=policy["metadata"]["best_validation_mae"],
                       environment_steps=policy["metadata"]["environment_steps"],
                       agent_updates=policy["metadata"]["updates"])
        else:
            row.update(label_mode=policy["metadata"]["label_mode"], fit_seconds=policy["metadata"]["fit_seconds"])
        rows.append(row)
        for index, block in enumerate(np.array_split(np.arange(len(forecasts)), 4), 1):
            score = float(forecasts.mae.iloc[block].mean())
            reference = float(baseline.mae.iloc[block].mean())
            quarters.append({"policy": policy["id"], "quarter": index, "mae": score,
                             "native_mae": reference, "gain_pct": 100 * (1 - score / reference)})
        losses = forecasts.mae.to_numpy()
        tails.append({"policy": policy["id"], "p90_mae": np.quantile(losses, .9),
                      "p95_mae": np.quantile(losses, .95),
                      "worst_1pct_mae": np.sort(losses)[-int(np.ceil(.01 * len(losses))):].mean(),
                      "native_p95": np.quantile(baseline.mae, .95)})
    results = pd.DataFrame(rows)
    results.to_csv(args.output / "policy_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audits).to_csv(args.output / "metric_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quarters).to_csv(args.output / "temporal_quarters.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tails).to_csv(args.output / "tail_metrics.csv", index=False, encoding="utf-8-sig")

    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for axis, method, title in zip(axes, ("onenet", "fsnet", "dsof"), ("OneNet", "FSNet", "DSOF")):
        subset = results[(results.method == method) & (results.family == "RL")]
        values = [subset.iloc[0].native_mae, subset.iloc[0].frozen_mae, *subset.mae.tolist()]
        bars = axis.bar(np.arange(4), values, width=.63, color=["#72968b", "#b4b6bf", "#80b5d6", "#286c9c"])
        axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
        axis.set_xticks(range(4), ["Native", "Frozen", "MLP\n128–64", "MLP\n256–128"])
        axis.set_ylim(0, max(values) * 1.18)
        axis.set_title(title, loc="left")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#edf0f2")
    axes[0].set_ylabel("MAE ↓")
    save_figure(figure, args.output / "rl_accuracy")

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for axis, teacher in zip(axes, ("greedy", "beam")):
        subset = results[results.family == teacher]
        values = [subset.iloc[0].native_mae, subset.iloc[0].frozen_mae, *subset.mae.tolist()]
        labels = ["Native", "Frozen", *[label.replace(" ", "\n") for label in subset.label]]
        colors = ["#72968b", "#b4b6bf"] + (["#efb47a"] * 4 if teacher == "greedy" else ["#71a8cb"] * 4)
        bars = axis.bar(range(6), values, color=colors, width=.65)
        axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        axis.set_xticks(range(6), labels, fontsize=9)
        axis.set_ylim(0, .91)
        axis.set_title(f"FSNet · {teacher.title()} supervision", loc="left")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#edf0f2")
    axes[0].set_ylabel("MAE ↓")
    save_figure(figure, args.output / "supervised_accuracy")

    fsnet = results[results.method == "fsnet"].copy()
    fsnet["display"] = fsnet.family.replace({"RL": "RL", "greedy": "Greedy", "beam": "Beam"}) + " · " + fsnet.label
    colors = fsnet.family.map({"RL": "#2879ad", "greedy": "#df9857", "beam": "#6b9d7b"})
    figure, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for axis, column, title in zip(axes, ("mae_gain_pct", "step_reduction_pct"),
                                   ("MAE 降低（相对统一 Native）", "梯度步数减少（相对统一 Native）")):
        bars = axis.barh(range(len(fsnet)), fsnet[column], color=colors, height=.64)
        axis.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
        axis.axvline(0, color="#78838c", linewidth=.7)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("%")
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#edf0f2")
        axis.margins(x=.17)
    axes[0].set_yticks(range(len(fsnet)), fsnet.display, fontsize=10)
    axes[0].invert_yaxis()
    save_figure(figure, args.output / "fsnet_accuracy_updates")

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True)
    training_rows = []
    for axis, method, title in zip(axes, ("onenet", "fsnet", "dsof"), ("OneNet", "FSNet", "DSOF")):
        for architecture, color in (("mlp_128_64", "#2879ad"), ("mlp_256_128", "#dd8249")):
            directory = args.rl_run / method / architecture / "models"
            episodes = pd.read_csv(directory / "episodes.csv")
            metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            axis.plot(episodes.episode, episodes.validation_mae, color=color, linewidth=1.6,
                      label=architecture.replace("mlp_", "").replace("_", "–"))
            chosen = episodes[episodes.episode == metadata["selected_episode"]].iloc[0]
            axis.scatter([chosen.episode], [chosen.validation_mae], color=color, s=30, zorder=4)
            training_rows.append({"method": method, "architecture": architecture,
                                  "selected_episode": metadata["selected_episode"],
                                  "selected_validation_mae": chosen.validation_mae,
                                  "last_validation_mae": episodes.iloc[-1].validation_mae,
                                  "episodes": len(episodes)})
        axis.set_title(title, loc="left")
        axis.set_xlabel("Episode")
        axis.grid(axis="y", color="#edf0f2")
    axes[0].set_ylabel("Validation MAE ↓")
    axes[0].legend(frameon=False, fontsize=9)
    save_figure(figure, args.output / "rl_validation")
    pd.DataFrame(training_rows).to_csv(args.output / "rl_selection.csv", index=False)

    chosen = ["rl_fsnet_mlp_128_64", "greedy_mlp_baseline", "beam_mlp_baseline", "beam_mlp_hard_baseline"]
    labels = ["RL MLP 128–64", "Greedy MLP soft", "Beam MLP soft", "Beam MLP hard"]
    figure, axis = plt.subplots(figsize=(11.4, 3.7))
    for policy_id, label, color in zip(chosen, labels, ("#2166ac", "#eca18b", "#c43b32", "#555c64")):
        policy = next(item for item in policies if item["id"] == policy_id)
        forecasts = cached[str(policy["directory"])]
        baseline = cached[str(policy["baseline"] / "native")]
        blocks = np.arange(len(forecasts)) // 672
        gains = (baseline.mae - forecasts.mae).groupby(blocks).mean()
        axis.plot(np.arange(len(gains)) * 7, gains, label=label, color=color, linewidth=1.4)
    axis.axhline(0, color="#666666", linewidth=.8)
    axis.set_xlabel("距测试起点的天数")
    axis.set_ylabel("Native MAE − Policy MAE")
    axis.legend(frameon=False, ncol=2, fontsize=9)
    axis.grid(axis="y", color="#edf0f2")
    save_figure(figure, args.output / "fsnet_weekly_gain")
    print(results[["id", "mae", "mse", "mae_gain_pct", "frozen_gain_pct", "step_reduction_pct",
                   "runtime_reduction_pct", "point_win_pct"]].round(4).to_string(index=False))
    print(f"Audited {len(audits)} trajectories; saved analysis to {args.output}")


if __name__ == "__main__":
    main()
