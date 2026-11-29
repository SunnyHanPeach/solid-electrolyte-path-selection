"""Hold out the Bath VASP archive when evaluating short NEB timing pilots."""

import argparse
import bz2
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from statistics import median
import tarfile

from audit_neb_early_step_cost import LOOP, prepare_cases, summarize


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def trace(log, content):
    member = log["member"]
    if member.endswith(".gz"):
        content = gzip.decompress(content)
    elif member.endswith(".bz2"):
        content = bz2.decompress(content)
    if sha256(content).hexdigest() != log["log_sha256"]:
        raise ValueError(f"Uncompressed OUTCAR hash differs: {member}")
    ionic = [float(match[2]) for line in content.splitlines()
             if (match := LOOP.match(line)) and match[1]]
    return dict(path_id=log["band_id"], member=member, ionic_wall_seconds=ionic)


def read_traces(archive_path, selected, workers):
    seen, pending, output = set(), set(), []
    with (tarfile.open(archive_path, "r|*") as archive,
          ProcessPoolExecutor(max_workers=workers) as executor):
        for member in archive:
            key = PurePosixPath(member.name).as_posix()
            if key not in selected or not member.isfile():
                continue
            if key in seen:
                raise ValueError(f"Duplicate archive member: {key}")
            seen.add(key)
            pending.add(executor.submit(trace, selected[key], archive.extractfile(member).read()))
            if len(pending) >= 2 * workers:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                output.extend(job.result() for job in finished)
            if len(seen) % 30 == 0:
                print(f"Read {len(seen)}/{len(selected)} original selected OUTCAR members", flush=True)
        output.extend(job.result() for job in pending)
    if seen != set(selected):
        raise ValueError(f"{len(set(selected)-seen)} eligible archive members could not be read")
    by_path = defaultdict(list)
    for item in sorted(output, key=lambda row: row["member"]):
        by_path[item["path_id"]].append(item)
    return by_path


def shared_endpoint_candidates(bands, bath_logs):
    """Inventory adjacent logs without inferring an endpoint match from location alone."""
    by_parent = defaultdict(list)
    for log in bath_logs:
        member = PurePosixPath(log["member"])
        if member.parent.name.upper() in {"START", "END", "INITIAL", "FINAL"}:
            by_parent[member.parent.parent.as_posix()].append(log)
    result = []
    for band in bands:
        band_id = band["band_id"]
        possible = by_parent[PurePosixPath(band_id).parent.as_posix()]
        for log in possible:
            result.append(dict(
                band_id=band_id, candidate_member=log["member"], path_stage=log["image_or_stage"],
                elapsed_seconds=log["elapsed_seconds"], total_cores=log["total_cores"],
                log_sha256=log["log_sha256"], overlap_evidence="adjacent_directory_only",
            ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "bath_ledger", "reference_ledger", "reference_traces", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    bands = [row for row in rows(args.bath_ledger / "path_timing.csv")
             if row["band_group_verified"] == "True"
             and row["all_interior_report_relaxation_stop"] == "True"]
    expected = {row["band_id"]: int(row["expected_internal_images"]) for row in bands}
    bath_logs = rows(args.bath_ledger / "outcar_timings.csv")
    selected = {row["member"]: row for row in bath_logs
                if row["band_id"] in expected and row["image_or_stage"].isdigit()
                and 1 <= int(row["image_or_stage"]) <= expected[row["band_id"]]
                and row["archive_variant"] == "primary" and row["cores_per_image"]}
    if len(selected) != sum(expected.values()):
        raise ValueError("The verified Bath bands do not have all expected internal logs")
    cases = prepare_cases(bands, read_traces(args.archive, selected, args.workers))

    reference = defaultdict(list)
    with args.reference_traces.open(encoding="utf-8") as handle:
        for line in handle:
            sample = json.loads(line)
            reference[sample["path_id"]].append(sample)
    training = prepare_cases(rows(args.reference_ledger / "path_timing.csv"), reference)
    if len({row["material"] for row in training}) < 3:
        raise ValueError("Incomplete reference material coverage")
    predictions = []
    for case in cases:
        compatible = [row for row in training if row["kind"] == case["kind"]]
        use = compatible if len(compatible) >= 3 else training
        baseline_steps = median(row["median_complete_ionic_steps"] for row in use)
        baseline_cost = median(row["actual_core_hours"] for row in use)
        for steps, seconds in case["first_step_rates"].items():
            size = seconds * case["cores"] / 3600
            predictions.append(dict(
                path_id=case["path_id"], held_out_material="bath_spinel", pilot_steps=steps,
                training_cases=len(use), training_median_ionic_steps=baseline_steps,
                pilot_core_hours=steps * size, stage_actual_core_hours=case["actual_core_hours"],
                predicted_stage_core_hours=baseline_steps * size,
                median_cost_baseline_core_hours=baseline_cost,
            ))
    if not predictions:
        raise ValueError("No Bath timing pilot cases recovered")
    candidates = shared_endpoint_candidates(bands, bath_logs)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in (("pilot_cost_predictions.csv", predictions),
                         ("unverified_endpoint_candidates.csv", candidates)):
        if values:
            with (args.output / name).open("x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=values[0])
                writer.writeheader()
                writer.writerows(values)
    summary = dict(
        bath_verified_bands=len(bands), bath_internal_image_logs=len(selected),
        bath_pilot_cases=len(cases), independent_reference_cases=len(training),
        directory_based_endpoint_candidates=len(candidates),
        bands_with_directory_based_endpoint_candidates=len({row["band_id"] for row in candidates}),
        models=summarize(predictions),
    )
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
