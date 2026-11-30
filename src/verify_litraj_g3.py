"""Independently verify G3's mixed-state predictions and factorial effects."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from audit_litraj_training_effects import write_csv
from verify_litraj_g1 import rows


ARMS = ("Path-Full", "Path-Energy", "Replay-Full", "Replay-Energy")
STAGES = ("early", "late")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_case(folder, reference, seed):
    prepared = json.loads((folder / "prepared.json").read_bytes())
    if (prepared["seed"], prepared["adam_steps"], prepared["g2_scores_sha256"]) != (
        seed, {"early": 35, "late": 735}, digest(reference)
    ):
        raise ValueError("Wrong seed, optimizer checkpoints or G2 reference")
    base = {(r["stage"], r["arm"], r["path_id"]): r for r in rows(reference)}
    truth = {r["path_id"]: (r["family"], float(r["reference_eV"])) for r in base.values()}
    if len(truth) != 62:
        raise ValueError("Unexpected G2 panel")
    curves, scores = defaultdict(dict), {}
    for r in rows(folder / "image_predictions.csv"):
        key = r["cell"], r["arm"], r["path_id"]
        i, e = int(r["image"]), float(r["energy_eV"])
        if i in curves[key] or not np.isfinite(e) or int(r["seed"]) != seed:
            raise ValueError("Duplicate image or wrong seed")
        curves[key][i] = e
    reused, fresh = 0, 0
    for r in rows(folder / "path_scores.csv"):
        key = r["cell"], r["arm"], r["path_id"]
        cell, arm, path = key
        family, dft = truth[path]
        if key in scores or r["family"] != family or float(r["reference_eV"]) != dft:
            raise ValueError("Wrong evaluation path")
        identity = prepared["cells"][cell]
        if identity["reused_g2"]:
            arm = arm.replace("Path-", f"Path-{prepared['frame']}-", 1)
            archived = base[identity["model_stage"], arm, path]
            barrier = float(archived["barrier_eV"])
            reused += 1
        else:
            curve = curves[key]
            if set(curve) != set(range(7)):
                raise ValueError("Incomplete predicted path")
            barrier = max(curve.values()) - curve[0]
            fresh += 1
        error = 1000 * abs(barrier - dft)
        np.testing.assert_allclose([barrier, error], [float(r["barrier_eV"]), float(r["error_meV"])],
                                   rtol=0, atol=1e-9)
        scores[key] = error
    if len(scores) != 16*62 or fresh != len(curves):
        raise ValueError("Wrong G3 prediction coverage")
    groups = defaultdict(list)
    for path, (family, _) in truth.items():
        groups[family].append(path)
    n = len(groups)
    stats = {}
    known = {}
    for m in STAGES:
        for a in STAGES:
            name = f"{m}_model_{a}_adam"
            family = np.array([np.mean([sum(sign*scores[name, arm, p] for sign, arm in zip(
                (1, -1, -1, 1), ARMS, strict=True)) for p in groups[f]]) for f in sorted(groups)])
            stats[m, a] = family
            known[f"{m} model / {a} Adam"] = family
    ee, el, le, ll = (stats[m, a] for m in STAGES for a in STAGES)
    known.update({
        "model main effect": (le+ll-ee-el)/2, "Adam main effect": (el+ll-ee-le)/2,
        "model by Adam interaction": ll-le-el+ee,
        "model effect with early Adam": le-ee, "model effect with late Adam": ll-el,
        "Adam effect with early model": el-ee, "Adam effect with late model": ll-le,
        "matched late minus matched early": ll-ee,
    })
    summary = rows(folder / "contrasts.csv")
    if n != 42 or len(summary) != 12:
        raise ValueError("Wrong family or comparison count")
    bootstrap = np.random.default_rng(20261128).multinomial(n, np.full(n, 1/n), size=10000) / n
    for row in summary:
        d = known[row["contrast"]]
        lo, hi = np.quantile(bootstrap @ d, [.025, .975])
        np.testing.assert_allclose([d.mean(), lo, hi],
                                   [float(row[k]) for k in ("mean_meV", "low95_meV", "high95_meV")], rtol=0, atol=1e-9)
    families = rows(folder / "family_contrasts.csv")
    if len(families) != n*len(summary):
        raise ValueError("Incomplete family contrasts")
    names = sorted(groups)
    for row in families:
        d = known[row["contrast"]][names.index(row["family"])]
        np.testing.assert_allclose(d, float(row["effect_meV"]), rtol=0, atol=1e-9)
    return summary, dict(seed=seed, new_images=fresh*7, new_paths=fresh, reused_paths=reused,
                         contrasts=len(summary), input_identity=prepared)


def audit(args):
    if not (args.run / "progress.log").read_text().strip().endswith("complete"):
        raise ValueError("The local G3 queue has not completed")
    summary, receipts = [], []
    for seed in (29, 43):
        source = args.run / f"seed{seed}"
        checked, receipt = verify_case(source, args.g2 / f"seed{seed}" / "path_scores.csv", seed)
        summary.extend(checked)
        receipts.append(receipt)
        dest = args.output / f"seed{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("prepared.json", "updates.csv", "image_predictions.csv", "path_scores.csv",
                     "contrasts.csv", "family_contrasts.csv"):
            copyfile(source / name, dest / name)
    write_csv(args.output / "confirmed_contrasts.csv", summary)
    copyfile(args.run / "progress.log", args.output / "progress.log")
    (args.output / "verification.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {sum(r['new_images'] for r in receipts)} images and {len(summary)} factorial contrasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "g2", "output"):
        parser.add_argument(name, type=Path)
    audit(parser.parse_args())
