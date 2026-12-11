#!/usr/bin/env python3
"""Report matching-phase tissue response differences for complete beats."""

import argparse
import csv
from pathlib import Path

import numpy as np


OBSERVABLES = {
    "mean_pressure_pa": 0.01,
    "rms_pressure_pa": 0.01,
    "mean_volume_strain": 1e-6,
}


def read_diagnostics(path):
    # Ignore a partially written final line during live monitoring.
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    reader = csv.DictReader(lines)
    fields = ("time_s", *OBSERVABLES)
    if not set(fields).issubset(reader.fieldnames or ()):
        raise ValueError("Diagnostics CSV is missing required columns")
    data = np.array([[float(row[name]) for name in fields] for row in reader])
    if data.size == 0:
        return np.empty(0), np.empty((0, len(OBSERVABLES)))
    times = data[:, 0]
    if not np.isfinite(data).all() or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected finite data with strictly increasing nonnegative times")
    return times, data[:, 1:]


def beat_waveform(times, data, period, index):
    start = index * period
    end = start + period
    interior = times[(times > start) & (times < end)]
    sample_times = np.r_[start, interior, end]
    return (sample_times - start) / period, interpolate(sample_times, times, data)


def interpolate(points, knots, values):
    return np.column_stack([np.interp(points, knots, values[:, i])
                            for i in range(values.shape[1])])


def compare(previous, current, relative_tolerance):
    prev_phase, prev_values = previous
    phase, values = current
    common = np.union1d(prev_phase, phase)
    before = interpolate(common, prev_phase, prev_values)
    after = interpolate(common, phase, values)
    delta = after - before
    waveform = np.max(np.abs(delta), axis=0)
    drift = np.abs(np.sum(0.5 * (delta[1:] + delta[:-1])
                          * np.diff(common)[:, None], axis=0))
    scale = np.maximum(np.ptp(before, axis=0), np.ptp(after, axis=0))
    tolerance = np.array(list(OBSERVABLES.values())) + relative_tolerance * scale
    return waveform, drift, tolerance


def report(times, data, period, skip, consecutive, relative_tolerance):
    print("beat,end_time_s,observable,min,max,waveform_max_difference,"
          "cycle_mean_drift,tolerance,beat_pass")
    if not len(times):
        print("Completed beats: 0. Periodicity was not established.")
        return False
    completed = int(np.floor((times[-1] + 1e-10 * period) / period))
    first = max(skip, int(np.ceil((times[0] - 1e-10 * period) / period)))
    streak = 0
    previous = None
    for index in range(first, completed):
        current = beat_waveform(times, data, period, index)
        if previous is None:
            waveform = drift = tolerance = np.full(len(OBSERVABLES), np.nan)
            passed = False
        else:
            waveform, drift, tolerance = compare(previous, current, relative_tolerance)
            passed = bool(np.all((waveform <= tolerance) & (drift <= tolerance)))
        for column, name in enumerate(OBSERVABLES):
            values = current[1][:, column]
            print(f"{index + 1},{(index + 1) * period:.12g},{name},"
                  f"{values.min():.9g},{values.max():.9g},{waveform[column]:.9g},"
                  f"{drift[column]:.9g},{tolerance[column]:.9g},{int(passed)}")
        streak = streak + 1 if passed else 0
        previous = current
    passed = streak >= consecutive
    result = "Periodicity criterion met." if passed else "Periodicity was not established."
    print(f"Simulated time: {times[-1]:.12g} s. Completed beats: {completed}. "
          f"Consecutive passing comparisons: {streak}. {result}")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("--period", required=True, type=float, help="Input period in seconds")
    parser.add_argument("--skip-beats", type=int, default=1)
    parser.add_argument("--consecutive", type=int, default=3)
    parser.add_argument("--relative-tolerance", type=float, default=0.01)
    parser.add_argument("--stop-file", type=Path,
                        help="Create the solver's optional stop marker when the criterion passes")
    args = parser.parse_args()
    if not (np.isfinite(args.period) and args.period > 0 and args.skip_beats >= 0
            and args.consecutive > 0 and np.isfinite(args.relative_tolerance)
            and args.relative_tolerance >= 0):
        parser.error("Invalid period, beat counts, or relative tolerance")
    try:
        times, data = read_diagnostics(args.diagnostics)
        passed = report(times, data, args.period, args.skip_beats, args.consecutive,
                        args.relative_tolerance)
        if passed and args.stop_file is not None:
            args.stop_file.touch()
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
