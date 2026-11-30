"""Independently rebuild the G1 barriers and family-matched MAE contrasts."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from audit_litraj_training_effects import write_csv


ARMS = ("Base", "Path-Full", "Path-Energy", "Replay-Full", "Replay-Energy")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_case(folder, baseline, receipt):
    curves, truth, errors = defaultdict(dict), {}, {}
    for row in rows(folder / "image_predictions.csv"):
        stage, arm, path = (row[key] for key in ("stage", "arm", "path_id"))
        image, value = int(row["image"]), float(row["energy_eV"])
        curve = curves[stage, arm, path]
        if image in curve or not np.isfinite(value):
            raise ValueError("Incorrect image predictions")
        curve[image] = value
    for row in rows(folder / "path_scores.csv"):
        stage, arm, path = (row[key] for key in ("stage", "arm", "path_id"))
        key = stage, arm, path
        family, dft = row["family"], float(row["reference_eV"])
        if key in errors or truth.setdefault(path, (family, dft)) != (family, dft) or baseline[path] != (family, dft):
            raise ValueError("Duplicate or changed reference after inference")
        curve = curves[key]
        if set(curve) != set(range(7)):
            raise ValueError("Incomplete energy series")
        barrier = max(curve.values()) - curve[0]
        error = 1000 * abs(barrier - dft)
        np.testing.assert_allclose([barrier, error], [float(row["barrier_eV"]), float(row["abs_error_meV"])],
                                   rtol=0, atol=1e-9)
        errors[key] = error
    if curves.keys() != errors.keys() or len(truth) != 62 or len(errors) != 15*62:
        raise ValueError("Incomplete path collection")
    groups = defaultdict(list)
    for path, (family, _) in truth.items():
        groups[family].append(path)
    if len(groups) != 42:
        raise ValueError("Incorrect family panel")
    weights = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42
    full = defaultdict(dict)
    for stage in ("early", "middle", "late"):
        for arm in ARMS:
            full[stage][arm] = np.asarray([np.mean([errors[stage, arm, p] for p in groups[f]])
                                          for f in sorted(groups)])
    contrasts = rows(folder / "contrasts.csv")
    if len(contrasts) != 21 or receipt["prefix_rows_recreated"] != 351:
        raise ValueError("Wrong audit coverage")
    for row in contrasts:
        group = full[row["stage"]]
        path_force = group["Path-Full"] - group["Path-Energy"]
        replay_force = group["Replay-Full"] - group["Replay-Energy"]
        lookup = {f"{arm} vs Base": group[arm]-group["Base"] for arm in ARMS[1:]}
        lookup.update({"Path force effect": path_force, "Replay force effect": replay_force,
                       "Path-by-force interaction": path_force - replay_force})
        values = lookup[row["contrast"]]
        lo, hi = np.quantile(weights @ values, [.025, .975])
        np.testing.assert_allclose([values.mean(), lo, hi],
                                   [float(row[k]) for k in ("mean_meV", "low95_meV", "high95_meV")], atol=1e-9, rtol=0)
    return contrasts, sum(len(c) for c in curves.values()), len(errors)


def audit(args):
    ended, status = (args.extracted / "final.status").read_text().split()
    if status != "0":
        raise ValueError("G1 did not complete")
    baseline = {r["path_id"]: (r["family"], float(r["DFT_forward_eV"])) for r in rows(args.prior_scores)}
    table, image_count, path_count, receipts = [], 0, 0, []
    for budget in (1, 2):
        for seed in (29, 43):
            relative = Path(f"budget{budget}/seed{seed}")
            folder = args.extracted / "results" / relative
            score = json.loads((folder / "scored.json").read_bytes())
            probe = json.loads((folder / "probe.json").read_bytes())
            if (probe["budget"], probe["seed"], probe["smoke"], score["models"], score["paths"], score["families"]) != (
                budget, seed, False, 15, 62, 42
            ):
                raise ValueError("Wrong G1 case identity")
            for name, claimed in score["output_sha256"].items():
                if digest(folder / f"{name}.csv") != claimed:
                    raise ValueError(f"Bad result hash: {relative}/{name}")
            checked, n_images, n_paths = verify_case(folder, baseline, probe)
            table += checked
            image_count += n_images
            path_count += n_paths
            receipts.append(dict(budget=budget, seed=seed, probe=probe, score=score))
            destination = args.output / relative
            destination.mkdir(parents=True, exist_ok=True)
            for path in folder.iterdir():
                copyfile(path, destination / path.name)
    write_csv(args.output / "confirmed_contrasts.csv", table)
    verification = dict(completed_utc=ended, cases=4, image_predictions_rebuilt=image_count,
                        path_scores_rebuilt=path_count, contrasts_rebuilt=len(table), receipts=receipts)
    (args.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    copyfile(args.extracted / "progress.log", args.output / "progress.log")
    print(f"Rebuilt {image_count} image predictions, {path_count} path scores and {len(table)} contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("extracted", "prior_scores", "output"):
        parser.add_argument(name, type=Path)
    audit(parser.parse_args())
