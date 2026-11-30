"""Independently rebuild the G2 barriers and paired state-by-image comparisons."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from audit_litraj_training_effects import write_csv
from verify_litraj_g1 import rows


def check_seed(folder, seed, truth, protocol, g1):
    scores, curves = {}, defaultdict(dict)
    prepared = json.loads((folder / "prepared.json").read_bytes())
    if prepared["seed"] != seed or prepared["checkpoint_sha256"] != protocol["seeds"][str(seed)]["replay_checkpoint_sha256"]:
        raise ValueError("G2 preparation came from the wrong checkpoint")
    for row in rows(folder / "image_predictions.csv"):
        key = tuple(row[column] for column in ("stage", "arm", "path_id"))
        i, energy = int(row["image"]), float(row["energy_eV"])
        if i in curves[key] or not np.isfinite(energy) or int(row["seed"]) != seed:
            raise ValueError("Incorrect image prediction")
        curves[key][i] = energy
    for row in rows(folder / "path_scores.csv"):
        stage, arm, path = (row[column] for column in ("stage", "arm", "path_id"))
        key = stage, arm, path
        if key in scores or set(curves[key]) != set(range(7)) or int(row["seed"]) != seed:
            raise ValueError("Incorrect score identity")
        family, dft = truth[path]
        if row["family"] != family or float(row["reference_eV"]) != dft:
            raise ValueError("Incorrect DFT reference or family")
        barrier = max(curves[key].values()) - curves[key][0]
        error = 1000 * abs(barrier-dft)
        np.testing.assert_allclose([barrier, error], [float(row["barrier_eV"]), float(row["error_meV"])],
                                   rtol=0, atol=1e-9)
        scores[key] = error
    if curves.keys() != scores.keys() or len(scores) != 26*62:
        raise ValueError("G2 path prediction coverage differs")
    families = defaultdict(list)
    for path, (family, _) in truth.items():
        families[family].append(path)
    names = sorted(families)
    if len(names) != 42:
        raise ValueError("Incorrect family count")
    effects, replay_effects, path_effects = {}, {}, {}
    for stage in protocol["anchors"]:
        def mean(arm):
            return np.array([np.mean([scores[stage, arm, p] for p in families[f]]) for f in names])

        replay_effects[stage] = mean("Replay-Full") - mean("Replay-Energy")
        for frame in range(1, 6):
            path_effects[stage, frame] = mean(f"Path-{frame}-Full") - mean(f"Path-{frame}-Energy")
            effects[stage, frame] = path_effects[stage, frame] - replay_effects[stage]
    expected = {("Path-by-force interaction", stage, str(frame)): vals for (stage, frame), vals in effects.items()}
    for frame in range(1, 6):
        expected["Late minus early for same image", "paired", str(frame)] = effects["late", frame] - effects["early", frame]
    for stage in protocol["anchors"]:
        ends = (effects[stage, 1] + effects[stage, 5]) / 2
        for region in ("high", "internal"):
            arm = np.mean([effects[stage, row["frame"]] for row in protocol["images"] if row["region"] == region], axis=0)
            expected[f"Endpoints minus {region}", stage, "endpoints"] = ends-arm
    family_rows, estimates = rows(folder / "family_contrasts.csv"), rows(folder / "contrasts.csv")
    if len(family_rows) != 19*42 or len(estimates) != 19:
        raise ValueError("Wrong G2 comparison counts")
    for row in family_rows:
        key = tuple(row[column] for column in ("effect", "stage", "frame"))
        np.testing.assert_allclose(float(row["delta_meV"]), expected[key][names.index(row["family"])], rtol=0, atol=1e-9)
    bootstrap = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42
    for row in estimates:
        vector = expected[tuple(row[column] for column in ("effect", "stage", "frame"))]
        lo, hi = np.quantile(bootstrap @ vector, [.025, .975])
        np.testing.assert_allclose([vector.mean(), lo, hi],
                                   [float(row[key]) for key in ("mean_meV", "low95_meV", "high95_meV")], rtol=0, atol=1e-9)
    anchor = protocol["seeds"][str(seed)]["g1_late"]["frame"]
    archived, = [r for r in rows(g1 / "budget2" / f"seed{seed}" / "contrasts.csv")
                 if r["stage"] == "late" and r["contrast"] == "Path-by-force interaction"]
    difference = float(effects["late", anchor].mean()) - float(archived["mean_meV"])
    if abs(difference) > 0.01:
        raise ValueError("Local full-panel replay does not reproduce the exact G1 endpoint")
    split = [dict(seed=seed, stage=stage, frame=frame,
                  path_force_effect_meV=float(path_effects[stage, frame].mean()),
                  replay_force_effect_meV=float(replay_effects[stage].mean()))
             for stage in protocol["anchors"] for frame in range(1, 6)]
    return estimates, split, dict(seed=seed, image_predictions=sum(map(len, curves.values())),
                                 barriers=len(scores), contrasts=len(estimates), g1_late_difference_meV=difference,
                                 replay_trace_max_abs_difference=prepared["max_abs_replayed_trace_difference"])


def audit(args):
    if not (args.local_run / "progress.log").read_text().strip().endswith("complete"):
        raise ValueError("G2 supervisor did not complete")
    protocol = json.loads(args.protocol.read_bytes())
    base = {r["path_id"]: (r["family"], float(r["DFT_forward_eV"])) for r in rows(args.prior)}
    if len(base) != 62:
        raise ValueError("Incorrect baseline panel")
    contrasts, split, checks = [], [], []
    for seed in (29, 43):
        source = args.local_run / f"seed{seed}"
        result, components, evidence = check_seed(source, seed, base, protocol, args.g1)
        contrasts.extend(result)
        split.extend(components)
        checks.append(evidence)
        dest = args.output / f"seed{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("prepared.json", "updates.csv", "image_predictions.csv", "path_scores.csv",
                     "contrasts.csv", "family_contrasts.csv"):
            copyfile(source / name, dest / name)
    write_csv(args.output / "confirmed_contrasts.csv", contrasts)
    write_csv(args.output / "force_effect_components.csv", split)
    copyfile(args.local_run / "progress.log", args.output / "progress.log")
    (args.output / "verification.json").write_text(json.dumps(dict(
        protocol_sha256=sha256(args.protocol.read_bytes()).hexdigest(), seeds=checks), indent=2) + "\n", encoding="utf-8")
    print(f"{sum(r['image_predictions'] for r in checks)} image predictions and {len(contrasts)} contrasts verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local_run", "protocol", "prior", "g1", "output"):
        parser.add_argument(name, type=Path)
    audit(parser.parse_args())
