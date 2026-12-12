"""Run fixed-action forecasting and branched online adaptation experiments."""

import argparse
import copy
import csv
import json
import random
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

if __package__:
    from .update_experiment_intervals import select_intervals
else:
    from update_experiment_intervals import select_intervals

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from onlinetsf.decision.catalog import ActionCatalog
from onlinetsf.decision.preparation import prepare_experiment, save_json
from onlinetsf.decision.rollout import restore_rng, rng_state


def record_rollout(executor, rng, dataset, start_row: int, stop_row: int,
                   action, output: Path, *, target_mean: np.ndarray, target_std: np.ndarray,
                   snapshots: dict[int, Path] | None = None) -> None:
    """Record forecasts for first-target rows [start_row, stop_row)."""
    restore_rng(rng)
    executor.method.policy = action
    context_length = dataset.context_length
    start, stop = start_row - context_length, stop_row - context_length
    output.mkdir(parents=True, exist_ok=False)
    predictions = np.lib.format.open_memmap(
        output / "predictions.npy", mode="w+", dtype=np.float64,
        shape=(stop - start, dataset.horizon, dataset.num_targets),
    )
    with (output / "forecasts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["forecast_index", "target_start_row", "mae", "mse", "original_mae", "original_mse"])
        for offset, index in enumerate(range(start, stop)):
            row = index + context_length
            if snapshots is not None and row in snapshots:
                torch.save({"executor": executor, "rng": rng_state(), "target_start_row": row}, snapshots[row])
            context, target = dataset[index]
            prediction = executor.step(index, context, target, final=index == len(dataset) - 1)
            values = prediction.emission.prediction.double().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError(f"nonfinite prediction at target row {row} in {output}")
            error = values - target.double().numpy()
            original_error = error * target_std
            predictions[offset] = values * target_std + target_mean
            writer.writerow([index, row, np.abs(error).mean(), np.square(error).mean(),
                             np.abs(original_error).mean(), np.square(original_error).mean()])
    predictions.flush()


def run_case(args: argparse.Namespace, data: Path, annotations: Path | None, output: Path) -> None:
    branch = args.mode in ("branch", "both")
    global_run = args.mode in ("global", "both")
    intervals = select_intervals(data, annotations, offline_fraction=args.offline_fraction,
                                 horizon=args.horizon, lengths=tuple(args.lengths),
                                 synthetic=args.dataset_kind == "synthetic") if branch else []
    config = {
        "seed": 0,
        "threads": args.threads,
        "data": {"name": "labeled", "path": str(data.resolve()), "time_column": "date",
                 "context_length": args.context_length, "horizon": args.horizon,
                 "include_time_features": args.time_features},
        "forecast": {"profiles": str(args.profiles.resolve()), "strategy": args.strategy,
                     "device": args.device, "epochs": args.epochs, "batch_size": args.batch_size},
        "actions": str(args.actions.resolve()),
        "split": {"offline_fraction": args.offline_fraction,
                  "train_end_fraction": (1 + args.offline_fraction) / 2},
    }
    print(f"{data} [{args.strategy}]", flush=True)
    random.seed(0)
    np.random.seed(0)
    with TemporaryDirectory(prefix="onlinetsf-update-") as temporary:
        prepared = Path(temporary) / "prepared"
        prepare_experiment(config, ROOT, prepared)
        manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
        saved = torch.load(prepared / "online_start.pt", weights_only=False)

    source, dataset, initial_rng = saved["executor"], saved["dataset"], saved["rng"]
    source.record_events = source.track_metrics = False
    source.method.enable_search_mode(source)
    dataset.decision_values = None
    catalog = ActionCatalog.from_dict(manifest["catalog"], source.method.capabilities)
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name) or name.endswith(".") for name in catalog.ids):
        raise ValueError("action IDs must be usable as directory names")
    native_index = catalog.native_indices[0]
    frozen_index = next((i for i, action in enumerate(catalog.actions) if not action.units), None)
    if branch and frozen_index is None:
        raise ValueError("branch mode requires a Frozen action in the catalog")
    baselines = {"native": native_index, "frozen": frozen_index} if branch else {}
    first, stop = manifest["offline_end"], len(dataset.values) - dataset.horizon + 1
    scales = {"target_mean": np.asarray(manifest["target_mean"]), "target_std": np.asarray(manifest["target_std"])}
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"status": "running", "mode": args.mode, "dataset_kind": args.dataset_kind,
                "config": config, "data_sha256": manifest["data_sha256"], "action_catalog": catalog.to_dict(),
                "annotations": str(annotations.resolve()) if branch else None,
                "interval_lengths": args.lengths if branch else None,
                "offline_end_row": first, "online_stop_row": stop, "target_names": list(dataset.target_names),
                "target_mean": manifest["target_mean"], "target_std": manifest["target_std"],
                "prediction_scale": "original", "metric_scale": "offline-standardized; original_* in original units",
                "prediction_axes": ["forecasts.csv row", "horizon step", "target"], "baselines": {
                    name: catalog.ids[index] for name, index in baselines.items()}}
    save_json(output / "manifest.json", metadata)
    try:
        if branch:
            with (output / "intervals.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=intervals[0].keys())
                writer.writeheader()
                writer.writerows(intervals)
            snapshots = {}
            for baseline, action_index in baselines.items():
                directory = output / "snapshots" / baseline
                directory.mkdir(parents=True)
                snapshots[baseline] = {row: directory / f"row-{row}.pt"
                                       for row in sorted({window["start_row"] for window in intervals})}
                action_id = catalog.ids[action_index]
                print(f"  baseline {baseline} ({action_id})", flush=True)
                trajectory = output / "global" / action_id if global_run else output / "baselines" / baseline
                record_rollout(copy.deepcopy(source), initial_rng, dataset, first, stop,
                               catalog.actions[action_index], trajectory, snapshots=snapshots[baseline], **scales)

            for window in intervals:
                start, end, followup_end = (window[key] for key in ("start_row", "end_row", "followup_end_row"))
                print(f"  {window['id']} [{start}, {end}) -> [{end}, {followup_end})", flush=True)
                for baseline in baselines:
                    checkpoint = torch.load(snapshots[baseline][start], weights_only=False)
                    for action_id, action in zip(catalog.ids, catalog.actions):
                        active = copy.deepcopy(checkpoint["executor"])
                        directory = output / "branch" / window["id"] / f"from_{baseline}" / action_id
                        record_rollout(active, checkpoint["rng"], dataset, start, end, action,
                                       directory / "active", **scales)
                        end_rng = rng_state()
                        record_rollout(copy.deepcopy(active), end_rng, dataset, end, followup_end, action,
                                       directory / "keep", **scales)
                        record_rollout(active, end_rng, dataset, end, followup_end, catalog.actions[frozen_index],
                                       directory / "frozen", **scales)

        if global_run:
            for index, (action_id, action) in enumerate(zip(catalog.ids, catalog.actions)):
                if index in baselines.values():
                    continue
                print(f"  global {action_id}", flush=True)
                record_rollout(copy.deepcopy(source), initial_rng, dataset, first, stop, action,
                               output / "global" / action_id, **scales)
        metadata["status"] = "complete"
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_json(output / "manifest.json", metadata)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("branch", "global", "both"), required=True)
    parser.add_argument("--dataset-kind", choices=("real", "synthetic"), required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="CSV, synthetic case directory, or synthetic root")
    parser.add_argument("--annotations", type=Path, help="real branch directory with intervals.csv and drift_points.csv")
    parser.add_argument("--model", required=True, help="onenet, tcn, patchtst, dlinear, or a strategy in --profiles")
    parser.add_argument("--profiles", type=Path, default=ROOT / "configs" / "profiles.yaml")
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device such as cuda:0")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--offline-fraction", type=float, default=0.2)
    parser.add_argument("--time-features", action=argparse.BooleanOptionalAction, default=True,
                        help="include calendar covariates from the date column (default: enabled)")
    parser.add_argument("--lengths", nargs="+", type=int, default=[96, 104, 112, 120, 128],
                        help="active lengths in forecast origins; one real window per length and category")
    args = parser.parse_args(argv)
    if min(args.context_length, args.horizon, args.epochs, args.batch_size, args.threads, *args.lengths) <= 0:
        parser.error("context, horizon, epochs, batch size, threads and lengths must be positive")
    if not 0 < args.offline_fraction < 1:
        parser.error("offline fraction must be between 0 and 1")
    args.strategy = {"tcn": "tcn_ogd", "patchtst": "patchtst_ogd", "dlinear": "dlinear_ogd"}.get(args.model, args.model)
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.dataset_kind == "real":
        if not args.dataset.is_file() or (args.mode != "global" and args.annotations is None):
            parser.error("real runs require a CSV and real branch runs also require --annotations")
        run_case(args, args.dataset, args.annotations, args.output)
    else:
        if args.mode != "branch":
            parser.error("synthetic experiments use --mode branch")
        if args.annotations is not None:
            parser.error("synthetic cases use the annotations next to data.csv")
        if args.dataset.is_file():
            run_case(args, args.dataset, args.dataset.parent, args.output)
        elif (args.dataset / "data.csv").is_file():
            run_case(args, args.dataset / "data.csv", args.dataset, args.output)
        else:
            cases = sorted(args.dataset.glob("*/data.csv"))
            if not cases:
                parser.error(f"no synthetic cases found in {args.dataset}")
            for data in cases:
                run_case(args, data, data.parent, args.output / data.parent.name)


if __name__ == "__main__":
    main()
