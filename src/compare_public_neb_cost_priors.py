"""Hold out material families and studies when evaluating archived VASP cost proxies."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_cost_cases(directories):
    records = []
    for directory in directories:
        logs = defaultdict(list)
        for row in rows(directory / "outcar_timings.csv"):
            if (row["image_or_stage"].isdigit() and row["archive_variant"] == "primary"
                    and row["cores_per_image"] and row["atoms"] and row["kpoints"]):
                logs[(row["source"], row["band_id"])].append(row)
        for row in rows(directory / "path_timing.csv"):
            key = row["source"], row["band_id"]
            image_logs = logs[key]
            if (row["band_group_verified"] != "True" or
                    row["all_interior_report_relaxation_stop"] != "True" or
                    len(image_logs) != int(row["expected_internal_images"])):
                continue
            signature = {(int(log["atoms"]), int(log["kpoints"])) for log in image_logs}
            if len(signature) != 1:
                continue
            atoms, kpoints = signature.pop()
            public_families = {"titanate": "lithium_titanate", "cambridge": "niobium_tungsten_oxide",
                               "bath": "lithium_magnesium_aluminate_spinel"}
            family = key[1].split("/")[1] if key[0] == "saimat" else public_families[key[0]]
            records.append(dict(
                source=key[0], path_id=key[1], material_family=family, atoms=atoms,
                logged_kpoints=kpoints, internal_images=len(image_logs),
                ci=int(row["band_kind"] == "CI-NEB"), meta_gga=int(bool(row["incar_metagga"])),
                archived_band_core_hours=float(row["estimated_band_core_hours"]),
            ))
    if len(records) != len({(row["source"], row["path_id"]) for row in records}):
        raise ValueError("Duplicate inputs in the prior comparison")
    return records


def fit_predict(train, test):
    def log_cost(values):
        return np.log([row["archived_band_core_hours"] for row in values])

    def get_matrix(values):
        numeric = np.log([[row["atoms"], row["logged_kpoints"], row["internal_images"]]
                          for row in values])
        return np.column_stack((numeric, [[row["ci"], row["meta_gga"]] for row in values]))

    families = sorted({row["material_family"] for row in train})
    family_ids = np.asarray([row["material_family"] for row in train])
    family_indices = [np.flatnonzero(family_ids == label) for label in families]
    weights = np.zeros(len(train))
    for indexes in family_indices:
        weights[indexes] = 1 / (len(indexes) * len(families))
    training, testing = get_matrix(train), get_matrix(test)
    actual = log_cost(train)
    proxy = np.asarray([2, 1, 1, 0, 0])
    residuals = actual - training @ proxy
    median_cost = median(median(actual[indexes]) for indexes in family_indices)
    proxy_constant = median(median(residuals[indexes]) for indexes in family_indices)
    center = np.average(training, axis=0, weights=weights)
    scale = np.sqrt(np.average((training - center)**2, axis=0, weights=weights))
    scale[scale < 1e-9] = 1
    training_scaled, testing_scaled = (training - center) / scale, (testing - center) / scale
    y_mean = np.average(actual, weights=weights)
    weighted = training_scaled * weights[:, None]
    beta = np.linalg.solve(weighted.T @ training_scaled + np.eye(training.shape[1]),
                           weighted.T @ (actual - y_mean))
    return {
        "family_median_baseline": np.exp(np.full(len(test), median_cost)),
        "fixed_atoms2_kpoints_images_proxy": np.exp(proxy_constant + testing @ proxy),
        "regularized_geometry_and_protocol": np.exp(y_mean + testing_scaled @ beta),
    }


def fold(task):
    scope, label, records = task
    train = [row for row in records if row[scope] != label]
    test = [row for row in records if row[scope] == label]
    predictions = fit_predict(train, test)
    return [
        {**row, "split": scope, "held_out": label, "train_cases": len(train), "model": model,
         "predicted_core_hours": float(estimate)}
        for model, values in predictions.items() for row, estimate in zip(test, values)
    ]


def summarize(predictions):
    metrics = []
    for mode, model in sorted({(row["split"], row["model"]) for row in predictions}):
        group = [row for row in predictions if row["split"] == mode and row["model"] == model]
        subgroups = defaultdict(list)
        for row in group:
            subgroups[row["held_out"]].append(np.log(row["predicted_core_hours"] / row["archived_band_core_hours"]))
        metrics.append(dict(
            split=mode, model=model, folds=len(subgroups), cases=len(group),
            fold_macro_median_absolute_log_error=float(np.mean(
                [median(abs(error) for error in errors) for errors in subgroups.values()])),
            underestimated_by_over_25_percent=sum(
                row["predicted_core_hours"] < .75 * row["archived_band_core_hours"] for row in group),
        ))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("ledgers", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    records = read_cost_cases(args.ledgers)
    sources = {row["source"] for row in records}
    families = {row["material_family"] for row in records}
    if len(sources) < 2 or len(families) < 3:
        raise ValueError("The comparison needs more than one source and two material families")
    tasks = [("material_family", key, records) for key in sorted(families)]
    tasks += [("source", key, records) for key in sorted(sources)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        predictions = [row for batch in executor.map(fold, tasks) for row in batch]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "prior_holdout_predictions.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=predictions[0])
        writer.writeheader()
        writer.writerows(predictions)
    report = dict(
        accepted_cases=len(records), material_families=sorted(families), sources=sorted(sources),
        target="Archived internal-band phase estimated CPU core-hours",
        metrics=summarize(predictions),
    )
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
