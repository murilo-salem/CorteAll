"""Audit raw workbook logs against curated aggregate Blue series.

No raw log is treated as an independent trial. Only complete, unambiguous
value alignment can supply alternative timestamps for sensitivity analysis.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.analysis.real_cut_operational import build_frame_cache, fit_and_forecast, replay_committed
from coalhada.data.real_blue import load_traces


def raw_time(value) -> float | None:
    if isinstance(value, datetime):
        # Excel interpreted a decimal minute (e.g. 29.04) as April 29.
        return float(value.day + value.month / 100)
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def log_blocks(workbook: Path) -> list[dict]:
    book = load_workbook(workbook, read_only=True, data_only=True)
    blocks = []
    for sheet in book:
        if not sheet.title.startswith("log rep"):
            continue
        rows = list(sheet.values)
        if len(rows) < 6:
            continue
        header = rows[4]
        for time_col, name in enumerate(header):
            if str(name).strip() != "t(min)" or time_col + 1 >= len(header):
                continue
            if str(header[time_col + 1]).strip() != "Blue":
                continue
            records = []
            for row_number, row in enumerate(rows[5:], start=6):
                if time_col + 1 >= len(row):
                    continue
                minute = raw_time(row[time_col])
                try:
                    blue = float(row[time_col + 1])
                except (TypeError, ValueError):
                    continue
                if minute is not None and np.isfinite(blue):
                    records.append((minute, blue, row_number))
            if records:
                blocks.append({"sheet": sheet.title, "time_column": time_col + 1,
                               "records": records, "blue": [p[1] for p in records]})
    return blocks


def audit(workbook: Path) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    traces, _ = load_traces(workbook)
    blocks = log_blocks(workbook)
    rows = []
    recovered = {scenario: trace.copy() for scenario, trace in traces.items()}
    for scenario, trace in traces.items():
        signal = trace.blue.tolist()
        candidates = []
        for block in blocks:
            matcher = SequenceMatcher(None, signal, block["blue"], autojunk=False)
            best = matcher.find_longest_match(0, len(signal), 0, len(block["blue"]))
            candidates.append((best.size, best.a, best.b, block))
        candidates.sort(key=lambda p: (-p[0], p[3]["sheet"], p[3]["time_column"]))
        best_length, agg_start, raw_start, block = candidates[0]
        exact = best_length == len(signal) and agg_start == 0
        complete = [candidate for candidate in candidates if candidate[0] == len(signal) and candidate[1] == 0]
        offsets = []
        plausible = False
        consistent = False
        recovered_count = 0
        if exact:
            source = block["records"][raw_start:raw_start + len(signal)]
            original = trace.time_min.to_numpy(dtype=float)
            alternative = np.asarray([item[0] - source[0][0] for item in source])
            measured = ~trace.time_inferred.to_numpy(dtype=bool)
            offsets = (alternative[measured] - original[measured]).tolist()
            # The aggregate starts near zero but its first clock value varies.
            shift = float(np.median(original[measured] - alternative[measured]))
            alternative += shift
            error = np.abs(alternative[measured] - original[measured])
            plausible = bool(np.all(np.diff(alternative) > 0) and np.max(error) <= 0.10)
            alternatives = []
            for _, _, other_start, other_block in complete:
                other_source = other_block["records"][other_start:other_start + len(signal)]
                other = np.asarray([item[0] - other_source[0][0] for item in other_source])
                other += float(np.median(original[measured] - other[measured]))
                alternatives.append(other)
            consistent = bool(all(np.max(np.abs(other - alternative)) <= 0.10 for other in alternatives))
            if plausible and consistent:
                inferred = trace.time_inferred.to_numpy(dtype=bool)
                recovered_count = int(inferred.sum())
                if recovered_count:
                    recovered[scenario].loc[inferred, "time_min"] = alternative[inferred]
                    recovered[scenario].loc[inferred, "time_inferred"] = False
        rows.append({"scenario": scenario, "aggregate_points": len(signal), "sheet": block["sheet"],
                     "time_column": block["time_column"], "longest_exact_run": best_length,
                     "complete_exact_blue_match": exact, "full_match_blocks": len(complete),
                     "timestamps_plausible": plausible, "timestamps_consistent_across_matches": consistent,
                     "recovered_timestamps": recovered_count,
                     "max_time_difference_measured_min": None if not exact else
                         max(abs(x - np.median(offsets)) for x in offsets),
                     "raw_start_row": None if not exact else block["records"][raw_start][2]})
    return pd.DataFrame(rows), recovered


def timestamp_sensitivity(workbook: Path, recovered: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Paired LOSO with a fixed model/policy, without selecting on this variant."""
    primary, _ = load_traces(workbook)
    specs = [
        {"name": "clock_median", "model": "clock"},
        {"name": "legacy_ridge_all", "model": "legacy"},
        {"name": "ridge_full_a10", "model": "ridge", "features": "full", "alpha": 10.0},
    ]
    rows = []
    for source, traces in (("aggregate_primary", primary), ("raw_timestamps_if_exact", recovered)):
        cache = build_frame_cache(traces, specs)
        for spec in specs:
            for scenario in traces:
                train = tuple(i for i in traces if i != scenario)
                forecasts = fit_and_forecast(spec, train, (scenario,), traces, cache)[scenario]
                alarm = replay_committed(traces[scenario], forecasts, {"mode": "freeze", "deadline": 15.0})
                actual = float(traces[scenario].time_min.iloc[-1])
                rows.append({"source": source, "candidate": spec["name"], "scenario": scenario,
                             "actual_cut_min": actual, "alarm_min": alarm.alarm_min,
                             "absolute_error_min": abs(alarm.alarm_min - actual)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "coalhada" / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table, recovered = audit(args.workbook)
    table.to_csv(args.output / "real_cut_raw_log_audit.csv", index=False)
    sensitivity = timestamp_sensitivity(args.workbook, recovered)
    sensitivity.to_csv(args.output / "real_cut_raw_timestamp_sensitivity.csv", index=False)
    print(table.to_string(index=False))
    print(sensitivity.groupby(["source", "candidate"]).absolute_error_min.agg(["mean", "max"]).to_string())


if __name__ == "__main__":
    main()
