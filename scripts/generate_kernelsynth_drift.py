"""Generate the 4 x 4 controlled KernelSynth drift benchmark plus a spike.

Run from any directory: python /path/to/scripts/generate_kernelsynth_drift.py.
See scripts/KERNELSYNTH.md for equations, labels and intentional extensions.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import sklearn

if __package__:
    from .kernel_synth import UPSTREAM, sample_background, sample_periodic
else:
    from kernel_synth import UPSTREAM, sample_background, sample_periodic


CONTENTS = ("level", "period", "trend", "amplitude")
TRANSITIONS = ("sudden", "gradual", "incremental", "recurring")
CASES = tuple((content, transition) for content in CONTENTS for transition in TRANSITIONS)
CASES += (("transient_spike", "transient"),)
ROOT = Path(__file__).resolve().parents[1]


def transition_schedule(
    length: int, onset: int, width: int, transition: str, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Return realized concept weights, probabilities and labeled intervals."""
    progress = np.clip((np.arange(length) - onset) / width, 0.0, 1.0)
    probability = (np.arange(length) >= onset).astype(float)
    if transition == "sudden":
        return probability.copy(), probability, [(onset, onset + 1)]
    if transition == "gradual":
        # One shared row-level regime across channels, as in a mixture of concepts.
        return (rng.random(length) < progress).astype(float), progress, [(onset, onset + width)]
    if transition == "incremental":
        return progress.copy(), progress, [(onset, onset + width)]
    if transition != "recurring":
        raise ValueError(f"unknown transition: {transition}")
    probability[:] = 0.0
    events = []
    for start in (onset, onset + 2 * width):
        probability[start:start + width] = 1.0
        events.extend(((start, start + 1), (start + width, start + width + 1)))
    return probability.copy(), probability, events


def integrated_phase(weight: np.ndarray, period: float, factor: float) -> np.ndarray:
    """Advance phase using the previous interval's frequency; no phase resets."""
    frequency = 1.0 / (period * (1.0 + (factor - 1.0) * weight))
    return np.r_[0.0, np.cumsum(frequency[:-1])]


def synthesize_cases(
    *, length: int, num_features: int, max_kernels: int, onset: int, width: int,
    period: float, period_factor: float, amplitude_factor: float, level_shift: float,
    trend_slope: float, spike_height: float, spike_width: int, seed: np.random.SeedSequence,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Reuse the same latent paths for paired comparisons across all 17 cases."""
    streams = seed.spawn(3)
    background, kernels = sample_background(length, num_features, max_kernels, np.random.default_rng(streams[0]))
    schedules = {}
    schedule_rng = np.random.default_rng(streams[1])
    for transition in TRANSITIONS:
        schedules[transition] = transition_schedule(length, onset, width, transition, schedule_rng)
    base_phase = np.arange(length) / period
    phase_paths = [base_phase]
    for transition in TRANSITIONS:
        # Gradual drift mixes two complete concepts, not intermediate periods.
        weight = schedules["sudden"][0] if transition == "gradual" else schedules[transition][0]
        phase_paths.append(integrated_phase(weight, period, period_factor))
    seasonal = sample_periodic(np.array(phase_paths), num_features, np.random.default_rng(streams[2]))
    baseline = 0.25 * background + seasonal[0]
    values, annotations = {}, {}
    for content, transition in CASES:
        case = f"{content}-{transition}" if content != "transient_spike" else content
        if content == "transient_spike":
            weight = np.zeros(length)
            pulse = np.sin(np.pi * (np.arange(spike_width) + 1) / (spike_width + 1))
            weight[onset:onset + spike_width] = pulse / pulse.max()
            probability = (weight > 0).astype(float)
            events = [(onset, onset + spike_width)]
            output = baseline + spike_height * weight[:, None]
        else:
            weight, probability, events = schedules[transition]
            if content == "level":
                output = baseline + level_shift * weight[:, None]
            elif content == "amplitude":
                output = 0.25 * background + (1.0 + (amplitude_factor - 1.0) * weight[:, None]) * seasonal[0]
            elif content == "period":
                new_seasonal = seasonal[1 + TRANSITIONS.index(transition)]
                if transition == "gradual":
                    new_seasonal = np.where(weight[:, None] == 1.0, new_seasonal, seasonal[0])
                output = 0.25 * background + new_seasonal
            else:
                if transition == "gradual":
                    ramp = np.maximum(np.arange(length) - onset, 0) * weight
                else:
                    # Integrating slope keeps trend and period switches continuous.
                    ramp = np.r_[0.0, np.cumsum(weight[:-1])]
                output = baseline + (trend_slope / period) * ramp[:, None]
        values[case] = output
        annotations[case] = {"weight": weight, "probability": probability, "events": events,
                             "content": content, "transition": transition}
    latent = {"background_kernels": kernels, "baseline": baseline}
    return values, annotations, latent


def write_csv(path: Path, fields: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def write_case(directory: Path, values: np.ndarray, annotation: dict, manifest: dict) -> None:
    """Match the real-data annotation schema without inventing detector votes."""
    directory.mkdir(parents=True, exist_ok=False)
    length, num_features = values.shape
    features = [f"value_{index}" for index in range(num_features)]
    start = datetime.fromisoformat(manifest["start_time"])
    dates = [(start + timedelta(seconds=index * manifest["sample_period_seconds"])).isoformat(sep=" ")
             for index in range(length)]
    phases = np.full(length, "stable", dtype="U11")
    phases[:manifest["calibration_rows"]] = "calibration"
    event_ids = np.zeros(length, dtype=int)
    points = np.zeros(length, dtype=int)
    events = []
    for event_id, (left, right) in enumerate(annotation["events"], 1):
        phases[left:right] = "drift"
        event_ids[left:right] = event_id
        points[left] = 1
        events.append([event_id, left, dates[left], left, right, dates[right - 1], left, right,
                       annotation["content"], annotation["transition"]])
    boundaries = np.r_[0, np.flatnonzero(phases[1:] != phases[:-1]) + 1, length]
    interval_ids = np.empty(length, dtype=int)
    intervals = []
    for interval_id, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:]), 1):
        interval_ids[left:right] = interval_id
        intervals.append([interval_id, phases[left], left, right, right - left, dates[left], dates[right - 1]])
    write_csv(directory / "data.csv", ["date", *features],
              ([dates[index], *values[index]] for index in range(length)))
    write_csv(directory / "labeled_data.csv", ["date", *features, "annotation_index", "annotation_phase",
              "annotation_interval_id", "drift_event_id", "is_drift_point", "annotation_concept_weight",
              "annotation_new_concept_probability"],
              ([dates[index], *values[index], index, phases[index], interval_ids[index], event_ids[index],
                points[index], annotation["weight"][index], annotation["probability"][index]]
               for index in range(length)))
    write_csv(directory / "drift_points.csv", ["event_id", "detection_index", "detection_time", "start_index",
              "end_index_exclusive", "last_alarm_time", "transition_start_index", "transition_end_index_exclusive",
              "content", "transition"], events)
    write_csv(directory / "intervals.csv", ["interval_id", "phase", "start_index", "end_index_exclusive",
              "rows", "start_time", "last_time"], intervals)
    manifest = dict(manifest, dataset=directory.name, rows=length, feature_columns=features, time_column="date",
                    content=annotation["content"], transition=annotation["transition"],
                    affected_variables=features, drift_event_count=len(events),
                    phase_rows={phase: int(np.count_nonzero(phases == phase)) for phase in np.unique(phases)},
                    files={"data": "data.csv", "labeled_data": "labeled_data.csv", "events": "drift_points.csv",
                           "intervals": "intervals.csv"})
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "drift-kernelsynth")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--num-features", type=int, default=7)
    parser.add_argument("--max-kernels", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--onset", type=int, default=None)
    parser.add_argument("--transition-width", type=int, default=None)
    parser.add_argument("--calibration-rows", type=int, default=None)
    parser.add_argument("--period", type=float, default=48.0, help="base seasonal period in samples")
    parser.add_argument("--period-factor", type=float, default=2.0)
    parser.add_argument("--amplitude-factor", type=float, default=2.0)
    parser.add_argument("--level-shift", type=float, default=2.0, help="offset in seasonal prior RMS units")
    parser.add_argument("--trend-slope", type=float, default=0.5, help="level change per base seasonal cycle")
    parser.add_argument("--spike-height", type=float, default=6.0)
    parser.add_argument("--spike-width", type=int, default=1)
    parser.add_argument("--start-time", default="2000-01-01 00:00:00")
    parser.add_argument("--sample-period-seconds", type=float, default=900.0)
    args = parser.parse_args(argv)
    onset = args.length // 2 if args.onset is None else args.onset
    width = max(2, args.length // 8) if args.transition_width is None else args.transition_width
    calibration = args.length // 5 if args.calibration_rows is None else args.calibration_rows
    if min(args.repetitions, args.num_features, args.max_kernels) < 1 or args.length < 32:
        parser.error("repetitions, num-features, max-kernels must be positive; length must be >= 32")
    if not 2 <= calibration < onset or width < 2 or onset + 3 * width >= args.length:
        parser.error("need 2 <= calibration-rows < onset, width >= 2 and onset + 3*width < length")
    numbers = (args.period, args.period_factor, args.amplitude_factor, args.level_shift,
               args.trend_slope, args.spike_height, args.sample_period_seconds)
    if not all(np.isfinite(value) for value in numbers):
        parser.error("numeric parameters must be finite")
    if min(args.period, args.period * args.period_factor) < 4 or max(args.period, args.period * args.period_factor) > args.length / 4:
        parser.error("old and new periods must be between 4 and length/4 samples")
    if args.amplitude_factor <= 0 or args.amplitude_factor == 1 or args.period_factor == 1:
        parser.error("amplitude-factor must be positive; period/amplitude factors must differ from 1")
    if args.level_shift == 0 or args.trend_slope == 0 or args.spike_height == 0:
        parser.error("level-shift, trend-slope and spike-height must be nonzero")
    if args.sample_period_seconds <= 0 or not 1 <= args.spike_width < args.length - onset:
        parser.error("sample-period-seconds must be positive and spike-width must leave a post-event tail")
    if args.seed < 0:
        parser.error("seed must be non-negative")
    datetime.fromisoformat(args.start_time)
    args.output.mkdir(parents=True, exist_ok=False)
    parameters = {key: value for key, value in vars(args).items() if key not in {"output", "onset", "transition_width", "calibration_rows"}}
    parameters.update(onset=onset, transition_width=width, calibration_rows=calibration)
    seeds = np.random.SeedSequence(args.seed).spawn(args.repetitions)
    summary = []
    for repetition, seed in enumerate(seeds):
        values, annotations, latent = synthesize_cases(
            length=args.length, num_features=args.num_features, max_kernels=args.max_kernels,
            onset=onset, width=width, period=args.period, period_factor=args.period_factor,
            amplitude_factor=args.amplitude_factor, level_shift=args.level_shift, trend_slope=args.trend_slope,
            spike_height=args.spike_height, spike_width=args.spike_width, seed=seed)
        manifest = {
            "generator": "KernelSynth with stationary background and controlled drift extensions", "upstream": UPSTREAM,
            "background_kernel_policy": "stationary_only_no_dotproduct",
            "source_kind": "synthetic_time_series", "label_kind": "synthetic_ground_truth",
            "seed": args.seed, "repetition": repetition, "seed_spawn_key": list(seed.spawn_key),
            "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
            "calibration_rows": calibration, "start_time": args.start_time,
            "sample_period_seconds": args.sample_period_seconds, "parameters": parameters,
            "background_kernels": latent["background_kernels"],
            "construction": "0.25 * prior-RMS-normalized stationary KernelSynth GP + zero-cycle-mean periodic GP; independent channels",
            "interval_rule": {"indices": "zero_based_half_open", "stable_meaning": "outside_injected_change_intervals_stationary_baseline_before_onset",
                              "drift_meaning": "known_change_interval_or_transient_anomaly_support",
                              "detection_index": "known_onset_not_detector_output", "last_alarm_time": "last_event_sample_not_detector_output"},
        }
        for case, data in values.items():
            name = f"{case}-{repetition:03d}"
            write_case(args.output / name, data, annotations[case], manifest)
            summary.append([name, annotations[case]["content"], annotations[case]["transition"], repetition,
                            args.length, args.num_features, len(annotations[case]["events"])])
        print(f"repetition={repetition} generated=17", flush=True)
    write_csv(args.output / "summary.csv", ["dataset", "content", "transition", "repetition", "rows", "features", "events"], summary)
    (args.output / "manifest.json").write_text(json.dumps({"parameters": parameters, "datasets": len(summary),
        "upstream": UPSTREAM, "background_kernel_policy": "stationary_only_no_dotproduct",
        "cases": [list(case) for case in CASES]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"generated={len(summary)} output={args.output.resolve()}")


if __name__ == "__main__":
    main()
