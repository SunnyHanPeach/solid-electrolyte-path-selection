"""Test whether short NEB timing pilots predict public band optimization costs."""

import argparse
import bz2
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
import json
import math
from pathlib import Path
import re
from statistics import median


LOOP = re.compile(rb"^\s*LOOP(\+)?:.*?real time\s*([0-9]+(?:\.[0-9]*)?)")
PILOT_STEPS = (1, 3, 5)


def load_trace(log, root):
    path = root / log["member"]
    opener = {".bz2": bz2.open, ".gz": gzip.open}.get(path.suffix, open)
    ionic, electronic = [], []
    with opener(path, "rb") as handle:
        for line in handle:
            match = LOOP.match(line)
            if match:
                (ionic if match[1] else electronic).append(float(match[2]))
    return dict(
        path_id=log["band_id"], image=int(log["image_or_stage"]),
        ionic_wall_seconds=ionic, electronic_wall_seconds=electronic,
        actual_elapsed_s=float(log["elapsed_seconds"]), log_sha256=log["log_sha256"],
    )


def prepare_cases(bands, traces):
    cases = []
    for row in bands:
        key = row["band_id"]
        if row["band_group_verified"] != "True" or row["all_interior_report_relaxation_stop"] != "True":
            continue
        images = traces[key]
        if len(images) != int(row["expected_internal_images"]) or not all(
            image["ionic_wall_seconds"] for image in images
        ):
            continue
        material = row["band_id"].split("/")[1]
        cases.append(dict(
            path_id=key, material=material, images=len(images), kind=row["band_kind"],
            actual_core_hours=float(row["estimated_band_core_hours"]),
            cores=int(row["vasp_band_total_cores"]),
            min_complete_ionic_steps=min(len(image["ionic_wall_seconds"]) for image in images),
            median_complete_ionic_steps=median(len(image["ionic_wall_seconds"]) for image in images),
            first_step_rates={p: max(sum(image["ionic_wall_seconds"][:p]) / p for image in images)
                              for p in PILOT_STEPS
                              if all(len(image["ionic_wall_seconds"]) >= p for image in images)},
        ))
    return cases


def leave_one_material_out(cases):
    records = []
    for case in cases:
        other = [row for row in cases if row["material"] != case["material"]]
        if not other:
            raise ValueError("Need at least two material families")
        same_kind = [row for row in other if row["kind"] == case["kind"]]
        training = same_kind if len(same_kind) >= 3 else other
        reference_steps = median(row["median_complete_ionic_steps"] for row in training)
        reference_hours = median(row["actual_core_hours"] for row in training)
        for steps, wall_time in case["first_step_rates"].items():
            prediction = wall_time * reference_steps * case["cores"] / 3600
            spent = wall_time * steps * case["cores"] / 3600
            records.append(dict(
                path_id=case["path_id"], held_out_material=case["material"], pilot_steps=steps,
                training_cases=len(training), training_median_ionic_steps=reference_steps,
                pilot_core_hours=spent, stage_actual_core_hours=case["actual_core_hours"],
                predicted_stage_core_hours=prediction, median_cost_baseline_core_hours=reference_hours,
            ))
    return records


def summarize(records):
    metrics = []
    for steps in PILOT_STEPS:
        subset = [record for record in records if record["pilot_steps"] == steps]
        if not subset:
            continue
        values = dict(pilot_steps=steps, path_cases=len(subset),
                      materials=len({row["held_out_material"] for row in subset}))
        actual = [row["stage_actual_core_hours"] for row in subset]
        for label, column in (
            ("pilot", "predicted_stage_core_hours"), ("baseline", "median_cost_baseline_core_hours")
        ):
            factors = [row[column] / cost for row, cost in zip(subset, actual)]
            values[f"{label}_median_absolute_log_error"] = median(abs(math.log(x)) for x in factors)
            values[f"{label}_underestimate_count"] = sum(x < 1 for x in factors)
        values["median_fraction_of_cost_used_by_pilot"] = median(
            row["pilot_core_hours"] / cost for row, cost in zip(subset, actual)
        )
        metrics.append(values)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with (args.ledger / "path_timing.csv").open(newline="", encoding="utf-8") as handle:
        bands = list(csv.DictReader(handle))
    passing = {row["band_id"] for row in bands if row["band_group_verified"] == "True"
               and row["all_interior_report_relaxation_stop"] == "True"}
    with (args.ledger / "outcar_timings.csv").open(newline="", encoding="utf-8") as handle:
        source = [row for row in csv.DictReader(handle) if row["band_id"] in passing
                  and row["cores_per_image"] and row["image_or_stage"].isdigit()
                  and row["archive_variant"] == "primary"]
    by_path = {key: [] for key in passing}
    args.output.mkdir(parents=True, exist_ok=True)
    with ((args.output / "step_traces.jsonl").open("x", encoding="utf-8") as out,
          ProcessPoolExecutor(max_workers=args.workers) as executor):
        for index, trace in enumerate(executor.map(partial(load_trace, root=args.raw_root), source), 1):
            by_path[trace["path_id"]].append(trace)
            out.write(json.dumps(trace, allow_nan=False) + "\n")
            if index % 30 == 0 or index == len(source):
                print(f"Checked {index}/{len(source)} per-image timing traces", flush=True)
    records = leave_one_material_out(prepare_cases(bands, by_path))
    if not records:
        raise SystemExit("No complete per-step timing for model comparison")
    with (args.output / "pilot_cost_predictions.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(dict(accepted_bands=len(passing), candidate_image_logs=len(source),
                       models=summarize(records)), handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
