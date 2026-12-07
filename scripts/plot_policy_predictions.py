"""Select a joint-benefit FSNet window and plot predictions and four-policy MAE."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_series(directory, data, channel, horizon):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary["prediction_scale"] != "original numeric channel units":
        raise ValueError(f"Expected original-scale predictions: {directory}")
    target = summary["target_names"].index(channel)
    predictions = np.load(directory / "predictions.npy", mmap_mode="r")
    targets = np.load(directory / "targets.npy", mmap_mode="r")
    if not 1 <= horizon <= predictions.shape[1]:
        raise ValueError("horizon must be one-based and inside the saved horizon")
    rows = pd.read_csv(directory / "forecasts.csv")
    raw_rows = rows.raw_target_start_index.to_numpy() + horizon - 1
    truth = np.asarray(targets[:, horizon - 1, target])
    if not np.allclose(truth, data[channel].to_numpy()[raw_rows], rtol=1e-6, atol=1e-5):
        raise ValueError(f"Saved targets do not match raw data: {directory}")
    return pd.DataFrame({"raw_row": raw_rows, "forecast_index": rows.forecast_index,
                         "date": pd.to_datetime(data.date.iloc[raw_rows].to_numpy()), "truth": truth,
                         "prediction": np.asarray(predictions[:, horizon - 1, target]),
                         "mae": rows.mae, "mse": rows.mse})


def select_window(frame, maes, length, stride):
    """Maximize the weakest gain over two policies, two baselines, and two MAE views."""
    starts = np.arange(0, len(frame) - length + 1, stride)
    candidates = pd.DataFrame({"start": starts, "stop": starts + length})
    improvements = []
    for kind in ("slice", "full"):
        means = {}
        for name in ("RL", "Beam", "Native", "Frozen"):
            values = (np.abs(frame[name].to_numpy() - frame.truth.to_numpy()) if kind == "slice"
                      else maes[name].to_numpy())
            cumulative = np.r_[0., np.cumsum(values)]
            means[name] = (cumulative[starts + length] - cumulative[starts]) / length
            candidates[f"{kind}_{name}_mae"] = means[name]
        for policy in ("RL", "Beam"):
            for baseline in ("Native", "Frozen"):
                gains = 1 - means[policy] / means[baseline]
                candidates[f"{kind}_{policy}_vs_{baseline}_gain_pct"] = 100 * gains
                improvements.append(gains)
    candidates["weakest_gain_pct"] = 100 * np.minimum.reduce(improvements)
    best = int(candidates.weakest_gain_pct.idxmax())
    if candidates.loc[best, "weakest_gain_pct"] <= 0:
        raise ValueError("No window improves both MAE views over both baselines at this length")
    candidates["selected"] = candidates.index == best
    return int(candidates.loc[best, "start"]), candidates


def plot_curves(frame, output, block, title, ylabel, include_truth):
    """Apply the same nonoverlapping averages to every displayed curve."""
    plotted = frame.groupby(np.arange(len(frame)) // block, sort=True).agg(
        {column: "mean" for column in frame.columns})
    figure, axis = plt.subplots(figsize=(12.8, 4.5))
    styles = {
        "RL": ("#2166ac", "-", 1.8, "Reinforcement Learning policy"),
        "Beam": ("#c43b32", "-", 1.8, "Beam search supervised learning policy"),
        "Native": ("#238b45", "--", 1.4, "Native"),
        "Frozen": ("#d98c00", ":", 1.8, "Frozen"),
    }
    if include_truth:
        styles["truth"] = ("#141414", "-", 1.5, "Ground truth")
    for column, (color, linestyle, width, label) in styles.items():
        axis.plot(plotted.date, plotted[column], color=color, linestyle=linestyle,
                  linewidth=width, label=label, alpha=.65)
    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axis.set_title(title, loc="left", pad=13, fontsize=13)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", color="#e5e9ed", linewidth=.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3 if include_truth else 2,
                frameon=False, fontsize=9)
    axis.margins(x=.005)
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(output.with_suffix(f".{extension}"), dpi=190, bbox_inches="tight")
    plt.close(figure)
    plotted.to_csv(output.with_suffix(".csv"), index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--rl-policy", type=Path,
                        default=root / "runs/ettm1_dqn_3x2_20261205_235857/fsnet/mlp_128_64/test/dqn")
    parser.add_argument("--beam-policy", type=Path,
                        default=root / "runs/ettm1_fsnet_full_20261205_211839/results/fsnet_beam/test/policy/classification/mlp_baseline")
    parser.add_argument("--baseline-root", type=Path,
                        default=root / "runs/ettm1_fsnet_full_20261205_211839/results/fsnet_beam/test")
    parser.add_argument("--data", type=Path, default=root / "data/ETTm1.csv")
    parser.add_argument("--channel", default="OT")
    parser.add_argument("--horizon", type=int, default=24, help="one-based prediction lead")
    parser.add_argument("--block", type=int, default=96, help="overview averaging block")
    parser.add_argument("--detail-start", type=int, help="omit to select a joint-benefit window")
    parser.add_argument("--detail-length", type=int, default=672, help="default seven days")
    parser.add_argument("--search-stride", type=int, default=96, help="candidate window spacing")
    parser.add_argument("--detail-block", type=int, default=4, help="detail averaging block")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.block, args.detail_block, args.detail_length, args.search_stride) < 1:
        raise ValueError("block sizes, window length and search stride must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "none"})
    data = pd.read_csv(args.data)
    directories = {"RL": args.rl_policy, "Beam": args.beam_policy,
                   "Native": args.baseline_root / "native", "Frozen": args.baseline_root / "frozen"}
    frame = None
    maes = None
    sources, metrics = {}, []
    for name, directory in directories.items():
        series = load_series(directory, data, args.channel, args.horizon)
        if frame is None:
            frame = series[["raw_row", "forecast_index", "date", "truth"]].copy()
            maes = series[["date"]].copy()
        elif not (np.array_equal(frame.raw_row, series.raw_row) and np.array_equal(frame.truth, series.truth)):
            raise ValueError("Forecast origins or ground truth differ across displayed policies")
        frame[name] = series.prediction
        maes[name] = series.mae
        sources[name] = str(directory.resolve())
        residual = series.prediction - series.truth
        metrics.append({"name": name, "channel": args.channel, "horizon": args.horizon,
                        "mae": float(np.abs(residual).mean()), "mse": float((residual ** 2).mean())})
    if args.detail_start is None:
        detail_start, candidates = select_window(frame, maes, args.detail_length, args.search_stride)
        candidates.to_csv(args.output / "window_candidates.csv", index=False, encoding="utf-8-sig")
    else:
        detail_start = args.detail_start
    stop = detail_start + args.detail_length
    if not 0 <= detail_start < stop <= len(frame):
        raise ValueError("Requested detail window falls outside the test period")
    excerpt = frame.iloc[detail_start:stop]
    mae_excerpt = maes.iloc[detail_start:stop]
    plot_curves(frame, args.output / "predictions_fsnet_overview", args.block,
                f"FSNet · {args.channel} · h={args.horizon}", args.channel, True)
    plot_curves(excerpt, args.output / "predictions_fsnet_detail", args.detail_block,
                f"FSNet · {args.channel} · h={args.horizon}", args.channel, True)
    plot_curves(mae_excerpt, args.output / "mae_fsnet_detail", args.detail_block,
                "FSNet · 预测误差", "MAE", False)
    window_metrics = []
    for name in directories:
        errors = excerpt[name] - excerpt.truth
        window_metrics.append({"name": name, "full_mae": float(mae_excerpt[name].mean()),
                               "slice_mae": float(np.abs(errors).mean()), "slice_mse": float((errors ** 2).mean())})
    pd.DataFrame(window_metrics).to_csv(args.output / "prediction_window_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics).to_csv(args.output / "prediction_slice_metrics.csv", index=False, encoding="utf-8-sig")
    metadata = {"sources": sources, "channel": args.channel, "horizon": args.horizon,
                "origins": len(frame), "overview_block": args.block,
                "detail_start": detail_start, "detail_length": len(excerpt), "detail_block": args.detail_block,
                "date_start": str(frame.date.iloc[0]), "date_end": str(frame.date.iloc[-1]),
                "detail_date_start": str(excerpt.date.iloc[0]), "detail_date_end": str(excerpt.date.iloc[-1]),
                "selection": "maximize weakest gain across RL/Beam, Native/Frozen, OT lead MAE/full MAE"
                if args.detail_start is None else "manual offset",
                "search_stride": args.search_stride,
                "mae_curve": "per-origin offline-standardized MAE over all 24 leads and 7 target channels"}
    (args.output / "prediction_sources.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(pd.DataFrame(window_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
