"""Recompute G4's path barriers and paired late-window contrasts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from audit_litraj_training_effects import write_csv
from verify_litraj_g1 import digest, rows


MILESTONES = (737, 751, 752, 760)
ARMS = ("Path-Full", "Path-Energy", "Replay-Full", "Replay-Energy")


def verify_case(folder, seed, references):
    prep = json.loads((folder / "prepared.json").read_bytes())
    if (prep["seed"], prep["anchor"], prep["end"], prep["insertion_steps"], prep["milestones"]) != (
        seed, 735, 760, [737, 752], list(MILESTONES)
    ):
        raise ValueError("Unexpected G4 timeline")
    names = {f"step{step}_{arm}.pt" for step in MILESTONES for arm in ARMS}
    if set(prep["models_sha256"]) != names:
        raise ValueError("Incomplete scoring model inventory")
    for name, claimed in prep["models_sha256"].items():
        if digest(folder / name) != claimed:
            raise ValueError("A saved checkpoint differs")
    images, errors = defaultdict(dict), {}
    for r in rows(folder / "image_predictions.csv"):
        key = int(r["step"]), r["arm"], r["path_id"]
        image, energy = int(r["image"]), float(r["energy_eV"])
        if int(r["seed"]) != seed or image in images[key] or not np.isfinite(energy):
            raise ValueError("Wrong or duplicated image prediction")
        images[key][image] = energy
    for r in rows(folder / "path_scores.csv"):
        path = r["path_id"]
        key = int(r["step"]), r["arm"], path
        if references[path] != (r["family"], float(r["reference_eV"])) or (
            int(r["seed"]) != seed or key in errors or set(images[key]) != set(range(7))
        ):
            raise ValueError("Wrong or duplicated path score")
        energy = images[key]
        barrier = max(energy.values()) - energy[0]
        error = 1000 * abs(barrier-references[path][1])
        np.testing.assert_allclose([barrier, error], [float(r["barrier_eV"]), float(r["error_meV"])],
                                   rtol=0, atol=1e-9)
        errors[key] = error
    if images.keys() != errors.keys() or len(errors) != 16*62:
        raise ValueError("Incomplete panel predictions")
    groups = defaultdict(list)
    for path, (family, _) in references.items():
        groups[family].append(path)
    names = sorted(groups)
    if len(names) != 42:
        raise ValueError("Unexpected family roster")
    expected, interaction = {}, {}
    for step in MILESTONES:
        by_arm = {arm: np.array([np.mean([errors[step, arm, p] for p in groups[f]]) for f in names])
                  for arm in ARMS}
        path_effect = by_arm["Path-Full"] - by_arm["Path-Energy"]
        replay_effect = by_arm["Replay-Full"] - by_arm["Replay-Energy"]
        interaction[step] = path_effect-replay_effect
        expected[step, "Path force effect"] = path_effect
        expected[step, "Replay force effect"] = replay_effect
        expected[step, "Path-by-force interaction"] = interaction[step]
    for before, after in zip(MILESTONES[:-1], MILESTONES[1:], strict=True):
        expected[after, f"Interaction step {after} minus {before}"] = interaction[after]-interaction[before]
    bootstrap = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42
    table, family_rows = rows(folder / "contrasts.csv"), rows(folder / "family_contrasts.csv")
    if len(table) != len(expected) or len(family_rows) != len(expected)*42:
        raise ValueError("Incomplete late-window contrast table")
    for r in table:
        d = expected[int(r["step"]), r["contrast"]]
        lo, hi = np.quantile(bootstrap @ d, [.025, .975])
        np.testing.assert_allclose([d.mean(), lo, hi], [float(r[k]) for k in ("mean_meV", "low95_meV", "high95_meV")],
                                   rtol=0, atol=1e-9)
    for r in family_rows:
        d = expected[int(r["step"]), r["contrast"]][names.index(r["family"])]
        np.testing.assert_allclose(d, float(r["effect_meV"]), rtol=0, atol=1e-9)
    return table, dict(seed=seed, images=len(images)*7, paths=len(errors), contrasts=len(table), preparation=prep)


def audit(args):
    if not (args.run / "progress.log").read_text().strip().endswith("complete"):
        raise ValueError("G4 queue is incomplete")
    references = {r["path_id"]: (r["family"], float(r["DFT_forward_eV"])) for r in rows(args.prior)}
    table, receipts = [], []
    for seed in (29, 43):
        folder = args.run / f"seed{seed}"
        checks, receipt = verify_case(folder, seed, references)
        table.extend(checks)
        receipts.append(receipt)
        destination = args.output / f"seed{seed}"
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("prepared.json", "image_predictions.csv", "path_scores.csv", "contrasts.csv",
                     "family_contrasts.csv", *(f"{arm}_trace.csv" for arm in ARMS)):
            copyfile(folder / name, destination / name)
    write_csv(args.output / "confirmed_contrasts.csv", table)
    copyfile(args.run / "progress.log", args.output / "progress.log")
    (args.output / "verification.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {sum(r['images'] for r in receipts)} image predictions and {len(table)} contrasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "prior", "output"):
        parser.add_argument(name, type=Path)
    audit(parser.parse_args())
