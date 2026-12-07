"""Plot action shares, grouped by update type, from saved experiment outputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


GROUPS = ("冻结", "中低学习率", "非梯度更新", "高学习率")
PALETTES = {
    "冻结": ("#b5b8bc", "#b5b8bc"),
    "中低学习率": ("#d7e9f6", "#1764a2"),
    "非梯度更新": ("#fee2d5", "#f9a18d"),
    "高学习率": ("#e76b5a", "#990d15"),
}
GRADIENT_UNITS = {
    "fsnet": {"base", "adapter", "head"},
    "onenet": {"time", "variable", "decision"},
    "dsof": {"teacher", "student", "online"},
}


def action_group(method, action):
    """Memory-only FSNet actions follow the requested non-parameter-update grouping."""
    units = set(action["units"])
    if not units:
        return "冻结"
    gradient_units = units & GRADIENT_UNITS[method]
    if not gradient_units:
        return "非梯度更新"
    rates = action.get("learning_rate_scales", {})
    if max(rates.get(unit, 1.0) for unit in gradient_units) > 1:
        return "高学习率"
    return "中低学习率"


def test_policies(rl_run, supervised_run):
    """Use the supervised FSNet baselines consistently in every comparison."""
    policies = []
    for method in ("onenet", "fsnet", "dsof"):
        for model in sorted((rl_run / method).glob("mlp_*/models/manifest.json")):
            metadata = json.loads(model.read_text(encoding="utf-8"))
            architecture = model.parents[1].name
            policies.append({
                "id": f"rl_{method}_{architecture}", "group": f"rl_{method}",
                "label": architecture.replace("mlp_", "MLP ").replace("_", "–"),
                "method": method, "family": "RL", "architecture": architecture,
                "directory": model.parents[1] / "test/dqn", "metadata": metadata,
                "baseline": (supervised_run / "results/fsnet_beam/test" if method == "fsnet"
                             else model.parents[1] / "test"), "model": model.parent / "model.pt",
            })
    for teacher in ("greedy", "beam"):
        base = supervised_run / f"results/fsnet_{teacher}"
        for model in sorted((base / "models/classification").glob("*/metadata.json")):
            metadata = json.loads(model.read_text(encoding="utf-8"))
            estimator = "MLP" if metadata["estimator"] == "mlp" else "RF"
            mode = metadata["label_mode"]
            policies.append({
                "id": f"{teacher}_{model.parent.name}", "group": f"{teacher}_fsnet",
                "label": f"{estimator} {mode}", "method": "fsnet", "family": teacher,
                "architecture": model.parent.name,
                "directory": base / "test/policy/classification" / model.parent.name,
                "metadata": metadata, "baseline": supervised_run / "results/fsnet_beam/test",
                "model": model.parent / "selector.pkl",
            })
    return policies


def plot_shares(records, catalog, method, title, output):
    """Place update-category brackets directly beside each action-stacked bar."""
    actions = {action["id"]: action for action in catalog["actions"]}
    used = {action for record in records for action, count in record["counts"].items() if count}
    unknown = used - actions.keys()
    if unknown:
        raise ValueError(f"Actions missing from persisted catalog: {sorted(unknown)}")
    ordered = []
    colors = {}
    for group in GROUPS:
        palette = LinearSegmentedColormap.from_list(group, PALETTES[group])
        members = [name for name, action in actions.items() if action_group(method, action) == group]
        samples = np.linspace(0, 1, max(2, len(members)))
        for index, name in enumerate(members):
            colors[name] = palette(samples[index])
            if name in used:
                ordered.append(name)
    figure, axis = plt.subplots(figsize=(max(5.5, 3.2 * len(records)) + 3.1, 5.8))
    positions = np.arange(len(records)) * 2.45
    bottom = np.zeros(len(records))
    for name in ordered:
        values = np.asarray([100 * row["counts"].get(name, 0) / row["total"] for row in records])
        axis.bar(positions, values, bottom=bottom, width=.85, color=colors[name],
                 edgecolor="white", linewidth=.65)
        for position, value, start in zip(positions, values, bottom):
            if value >= 6:
                red, green, blue, _ = colors[name]
                ink = "white" if .2126 * red + .7152 * green + .0722 * blue < .48 else "#17212b"
                label = name.replace("only_base+head", "only_base\n+head")
                label = label.replace("experts_slow_combination_fast", "experts_slow\ncombination_fast")
                label = label.replace("replay_slow_online_fast", "replay_slow\nonline_fast")
                axis.text(position, start + value / 2, f"{label}\n{value:.1f}%", ha="center", va="center",
                          fontsize=8.2, color=ink, linespacing=1.2)
        bottom += values
    for position, record in zip(positions, records):
        spans = []
        start = 0.
        for group in GROUPS:
            count = sum(record["counts"].get(name, 0) for name, action in actions.items()
                        if action_group(method, action) == group)
            height = 100 * count / record["total"]
            if height:
                spans.append((group, start, start + height))
            start += height
        label_positions = np.clip(np.asarray([(first + last) / 2 for _, first, last in spans]), 4, 96)
        for index in range(1, len(label_positions)):
            label_positions[index] = max(label_positions[index], label_positions[index - 1] + 7)
        if len(label_positions):
            label_positions[-1] = min(label_positions[-1], 96)
        for index in range(len(label_positions) - 2, -1, -1):
            label_positions[index] = min(label_positions[index], label_positions[index + 1] - 7)
        for (group, first, last), label_y in zip(spans, label_positions):
            bracket_x = position + .52
            middle = (first + last) / 2
            axis.plot([bracket_x - .06, bracket_x, bracket_x, bracket_x - .06],
                      [first, first, last, last], color="#59626b", linewidth=.8)
            axis.annotate(f"{group}\n{last - first:.1f}%", xy=(bracket_x, middle),
                          xytext=(position + .68, label_y), va="center", ha="left", fontsize=8.6,
                          arrowprops={"arrowstyle": "-", "color": "#77818a", "linewidth": .6},
                          linespacing=1.15)
    axis.set_xticks(positions, [row["label"] for row in records])
    axis.set_ylim(0, 100)
    axis.set_xlim(-.7, positions[-1] + 1.65)
    axis.set_yticks(np.arange(0, 101, 20), [f"{value}%" for value in range(0, 101, 20)])
    axis.set_ylabel("预测起点占比")
    axis.set_title(title, loc="left", fontsize=13, pad=13)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e8edf1", linewidth=.6)
    axis.spines[["top", "right"]].set_visible(False)
    legend_order = [name for group in reversed(GROUPS) for name in ordered
                    if action_group(method, actions[name]) == group]
    handles = [Patch(facecolor=colors[name], label=name) for name in legend_order]
    axis.legend(handles=handles, title="更新配置", loc="upper left", bbox_to_anchor=(1.01, 1),
                frameon=False, fontsize=8.6, title_fontsize=9.2,
                handlelength=1.2, labelspacing=.5, borderaxespad=0)
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(output.with_suffix(f".{extension}"), dpi=190, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--rl-run", type=Path, default=root / "runs/ettm1_dqn_3x2_20261205_235857")
    parser.add_argument("--supervised-run", type=Path, default=root / "runs/ettm1_fsnet_full_20261205_211839")
    parser.add_argument("--oracle-root", type=Path,
                        default=root / "runs/ettm1_fsnet_oracles_20261126_131042/fsnet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "none"})
    policies = test_policies(args.rl_run, args.supervised_run)
    individual = args.output / "individual"
    individual.mkdir(exist_ok=True)
    grouped = {}
    tables = []
    for policy in policies:
        summary = json.loads((policy["directory"] / "summary.json").read_text(encoding="utf-8"))
        forecasts = pd.read_csv(policy["directory"] / "forecasts.csv", usecols=["action_id"])
        counts = Counter(forecasts.action_id)
        expected = {key: value for key, value in summary["action_counts"].items() if value}
        if dict(counts) != expected or len(forecasts) != summary["forecasts"]:
            raise ValueError(f"Action counts differ from summary: {policy['directory']}")
        record = {**policy, "counts": counts, "total": len(forecasts)}
        grouped.setdefault(policy["group"], []).append(record)
        method_title = {"fsnet": "FSNet", "onenet": "OneNet", "dsof": "DSOF"}[policy["method"]]
        plot_shares([record], policy["metadata"]["catalog"], policy["method"],
                    f"{method_title} · {policy['family'].title()} · {policy['label']}", individual / policy["id"])
        for action in policy["metadata"]["catalog"]["actions"]:
            count = counts.get(action["id"], 0)
            tables.append({"policy": policy["id"], "label": policy["label"], "method": policy["method"],
                           "family": policy["family"], "period": "test", "action": action["id"],
                           "category": action_group(policy["method"], action), "count": count,
                           "total": len(forecasts), "percent": 100 * count / len(forecasts)})
    for group, records in grouped.items():
        method = records[0]["method"]
        family = records[0]["family"]
        method_title = {"fsnet": "FSNet", "onenet": "OneNet", "dsof": "DSOF"}[method]
        title = f"{method_title} · {family.title()}"
        plot_shares(records, records[0]["metadata"]["catalog"], method, title,
                    args.output / f"decisions_{group}")
    catalog = next(row["metadata"]["catalog"] for row in policies if row["method"] == "fsnet")
    teachers = []
    for name, relative in (("Greedy", "fixed32_data/sequence.csv"), ("Beam", "beam_oracle/sequence.csv")):
        sequence = pd.read_csv(args.oracle_root / relative)
        counts = Counter(sequence.action_id)
        teachers.append({"label": name, "counts": counts, "total": len(sequence)})
        plot_shares([teachers[-1]], catalog, "fsnet", f"FSNet · {name} 历史教师",
                    individual / f"teacher_{name.lower()}")
        for action in catalog["actions"]:
            count = counts.get(action["id"], 0)
            tables.append({"policy": f"teacher_{name.lower()}", "label": name, "method": "fsnet",
                           "family": name.lower(), "period": "history", "action": action["id"],
                           "category": action_group("fsnet", action), "count": count,
                           "total": len(sequence), "percent": 100 * count / len(sequence)})
    plot_shares(teachers, catalog, "fsnet", "FSNet · 历史教师轨迹", args.output / "decisions_teachers_history")
    combined = [
        {**teachers[0], "label": "Greedy oracle\n历史轨迹"},
        {**teachers[1], "label": "Beam search oracle\n历史轨迹"},
        {**next(record for record in grouped["beam_fsnet"] if record["id"] == "beam_mlp_baseline"),
         "label": "Supervised learning\nMLP"},
        {**grouped["rl_fsnet"][0], "label": "Reinforcement learning\nMLP (128–64)"},
        {**grouped["rl_fsnet"][1], "label": "Reinforcement learning\nMLP (256–128)"},
    ]
    plot_shares(combined, catalog, "fsnet", "FSNet · 决策分布", args.output / "decisions_fsnet_combined")
    table = pd.DataFrame(tables)
    table.to_csv(args.output / "action_shares.csv", index=False, encoding="utf-8-sig")
    table.groupby(["policy", "label", "method", "family", "period", "category"], sort=False,
                  as_index=False)[["count", "percent"]].sum().to_csv(
                      args.output / "category_shares.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(grouped) + 2} grouped decision-share figures to {args.output}")


if __name__ == "__main__":
    main()
