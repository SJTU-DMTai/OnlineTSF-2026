"""Select branch windows using the repository's drift annotation files."""

import csv
from pathlib import Path

import numpy as np


def select_intervals(data: Path, annotations: Path, *, offline_fraction: float,
                     horizon: int, lengths: tuple[int, ...], synthetic: bool) -> list[dict]:
    """Use zero-based first-target rows and half-open intervals throughout."""
    with data.open(encoding="utf-8", newline="") as handle:
        dates = [row["date"] for row in csv.DictReader(handle)]
    first = int(len(dates) * offline_fraction)
    stop = len(dates) - horizon + 1
    stable_spans = []
    phases = np.empty(len(dates), dtype="<U11")
    next_row = 0
    with (annotations / "intervals.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            start, end = int(row["start_index"]), int(row["end_index_exclusive"])
            if (not next_row == start < end <= len(dates) or dates[start] != row["start_time"]
                    or dates[end - 1] != row["last_time"]):
                raise ValueError(f"annotation intervals do not align with {data}: [{start}, {end})")
            phases[start:end] = row["phase"]
            if row["phase"] == "stable":
                stable_spans.append((start, end))
            next_row = end
    if next_row != len(dates):
        raise ValueError(f"annotations must cover every row of {data}")
    with (annotations / "drift_points.csv").open(encoding="utf-8", newline="") as handle:
        onsets = sorted(int(row["start_index"]) for row in csv.DictReader(handle))
    if not onsets or len(set(onsets)) != len(onsets) or any(
        not 0 <= row < len(dates) or phases[row] != "drift" for row in onsets
    ):
        raise ValueError(f"invalid drift onsets in {annotations}")

    # The active stable window's entire forecast horizon stays in the stable span.
    # The follow-up only needs to fit inside the dataset, for all three categories.
    candidates = {}
    for length in lengths:
        stable, drift, mixed = [], [], []
        latest = stop - 2 * length
        for lo, hi in stable_spans:
            begin = max(first, lo)
            end = min(hi - length - horizon + 1, latest)
            if begin <= end:
                stable.append(((begin + end) // 2, None))
        for previous, onset in zip([-1, *onsets], onsets):
            if first <= onset <= latest:
                drift.append((onset, onset))
            # Include a stable origin before this onset and a drift origin in the
            # active window. Real annotations can have a transition in between.
            left = max(first, previous + 1, onset - length + 1)
            right = min(onset, latest + 1)
            if left < right:
                stable_rows = left + np.flatnonzero(phases[left:right] == "stable")
                if len(stable_rows):
                    start = min(stable_rows, key=lambda row: abs(row - (onset - length // 2)))
                    mixed.append((int(start), onset))
        candidates[length] = {"stable": stable, "drift": drift, "mixed": mixed}

    result = []
    for kind_index, kind in enumerate(("stable", "drift", "mixed")):
        chosen = []
        if synthetic:
            # A drift window is anchored at the onset. Its equal-length
            # follow-up can make late events ineligible for this category.
            events = [None] if kind == "stable" else onsets
            if kind == "drift":
                events = [onset for onset in onsets if onset <= stop - 2 * min(lengths)]
                if not events:
                    raise ValueError(f"no drift onset leaves room for a window and follow-up in {data}; adjust --lengths")
            for index, onset in enumerate(events):
                offset = (kind_index + index) % len(lengths)
                for length in lengths[offset:] + lengths[:offset]:
                    matches = [(start, event) for start, event in candidates[length][kind] if event == onset]
                    if matches:
                        start, event = matches[0]
                        chosen.append((start, length, event))
                        break
                else:
                    raise ValueError(f"no feasible {kind} interval for onset {onset} in {data}; adjust --lengths")
        else:
            # Spread windows across the online run and avoid active overlap within
            # a category. Place longer windows first because they have fewer options.
            centers = np.linspace(first, stop, len(lengths) + 2)[1:-1]
            used_events = set()
            for length, center in sorted(zip(lengths, centers), reverse=True):
                matches = [(start, event) for start, event in candidates[length][kind]
                           if event not in used_events and all(
                               start + length <= other or other + size <= start
                               for other, size, _ in chosen)]
                if not matches:
                    raise ValueError(f"not enough {kind} intervals of length {length} in {data}; adjust --lengths")
                start, event = min(matches, key=lambda pair: abs(pair[0] + length / 2 - center))
                chosen.append((start, length, event))
                if event is not None:
                    used_events.add(event)
        for index, (start, length, onset) in enumerate(sorted(chosen), 1):
            result.append({"id": f"{kind}-{index:02d}", "kind": kind, "start_row": start,
                           "end_row": start + length, "followup_end_row": start + 2 * length,
                           "length": length, "drift_start_row": onset})
    return result
