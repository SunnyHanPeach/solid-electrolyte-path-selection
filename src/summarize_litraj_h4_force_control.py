"""Audit two H4 waves and estimate paired path-by-force contrasts on FP-DeErr."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from audit_litraj_training_effects import write_csv
from run_litraj_h4 import digest, encoded


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_outcome(folder, names, reference, scores):
    _, status = (folder / "final.status").read_text().split()
    if status != "0":
        raise ValueError(f"Unfinished outcome: {folder}")
    manifests, predicted = [], []
    for output in sorted(folder.glob("budget*/seed*/*/score")):
        budget, seed, method, _ = output.relative_to(folder).parts
        key = int(budget.removeprefix("budget")), int(seed.removeprefix("seed")), method
        meta = json.loads((output / "summary.json").read_bytes())
        if (meta["seed"], meta["paths"], meta["families"], meta["inference_precision"]) != (key[1], 62, 42, "float64"):
            raise ValueError(f"Wrong scoring identity: {output}")
        report = output.parent / "fits" / seed / meta["models"][method] / "done.json"
        receipt = json.loads(report.read_bytes())
        factor = {"Replay-Energy": 0, "Path-Energy": 0, "Path-Downweight": 0.5, "D0-Continuation": 1}[method]
        identity = receipt["identity"]
        if (identity["seed"], identity["steps"], identity["added_force_factor"]) != (key[1], 710 + 25 * key[0], factor):
            raise ValueError(f"Wrong model identity: {report}")
        if method == "Replay-Energy" and len(identity["replay_force_steps"]) != 25 * key[0]:
            raise ValueError(f"Incorrect Replay force dose: {report}")
        curves = defaultdict(dict)
        for row in rows(output / "image_predictions.csv"):
            path, image = row["path_id"], int(row["image"])
            if int(row["seed"]) != key[1] or row["arm"] != method or image in curves[path]:
                raise ValueError(f"Wrong or repeated image score: {output}")
            curves[path][image] = float(row["energy_eV"])
            predicted.append(dict(budget=key[0], **row))
        if set(curves) != set(reference) or any(set(curve) != set(range(7)) for curve in curves.values()):
            raise ValueError(f"Incomplete curves: {output}")
        reported = {row["path_id"]: row for row in rows(output / "path_scores.csv")}
        if key in scores or reported.keys() != reference.keys():
            raise ValueError(f"Wrong or duplicated path scores: {output}")
        result = {}
        for path, curve in curves.items():
            family, dft = reference[path]
            barrier = max(curve.values()) - curve[0]
            result[path] = 1000 * abs(barrier - dft)
            row = reported[path]
            if (row["family"], row["method"]) != (family, method):
                raise ValueError(f"Wrong path score identity: {output}")
            np.testing.assert_allclose(
                [barrier, dft, result[path]],
                [float(row[k]) for k in ("predicted_forward_eV", "DFT_forward_eV", "absolute_error_meV")],
                rtol=0, atol=1e-9)
        scores[key] = result
        manifests.append(dict(budget=key[0], seed=key[1], method=method, receipt=receipt,
                              scoring_receipt=meta))
    if {tuple(row[k] for k in ("budget", "seed", "method")) for row in manifests} != {
        (b, s, m) for b, methods in names.items() for s in (29, 43) for m in methods
    }:
        raise ValueError(f"Unexpected completed models: {folder}")
    return manifests, predicted


def report(args):
    prior, reference, scores = rows(args.prior), {}, defaultdict(dict)
    for row in prior:
        path = row["path_id"]
        ref = row["family"], float(row["DFT_forward_eV"])
        if reference.setdefault(path, ref) != ref:
            raise ValueError("Reference panel differs across archived runs")
        scores[int(row["budget"]), int(row["seed"]), row["method"]][path] = 1000 * abs(
            float(row["predicted_forward_eV"]) - ref[1])
    ref_hash = digest(args.reference)
    if ref_hash != "e211dc4a88fe5739218d6b1e47404624225c5a0d787f4dcce3ef61a5574087c4":
        raise ValueError("Wrong FP-DeErr reference archive")
    with gzip.open(args.reference, "rt", encoding="utf-8") as handle:
        structures = json.load(handle)["pathways"]
    groups = defaultdict(list)
    for path, (family, dft) in sorted(reference.items()):
        energies = [float(row["energy_total_eV"]) for row in structures[path]["dft_neb_reference"]["images"]]
        np.testing.assert_allclose(max(energies) - energies[0], dft, rtol=0, atol=1e-12)
        groups[family].append(path)
    if (len(reference), len(groups)) != (62, 42):
        raise ValueError("Wrong family weighting panel")

    h4, h4_images = load_outcome(args.h4, {1: ("D0-Continuation",),
                                   2: ("D0-Continuation", "Path-Energy", "Path-Downweight")}, reference, scores)
    force, force_images = load_outcome(args.force, {1: ("Replay-Energy", "Path-Energy", "Path-Downweight"),
                                                  2: ("Replay-Energy",)}, reference, scores)
    arrays = {key: np.array([np.mean([data[p] for p in paths]) for paths in groups.values()])
              for key, data in scores.items()}
    for receipt in h4 + force:
        key = tuple(receipt[k] for k in ("budget", "seed", "method"))
        meta = receipt["scoring_receipt"]
        if meta["reference_sha256"] != ref_hash or meta["panel_sha256"] != "533d2ce16c7c51ccb19b5c9fa45661b4deeb421a33306899dfc496d16d551936":
            raise ValueError("The scoring panel differs from the frozen panel")
        np.testing.assert_allclose(arrays[key].mean(), meta["mae_meV"][key[2]], rtol=0, atol=1e-9)
    # Reorder to the same family identity order as the freezing protocol before bootstrap.
    families = sorted(groups)
    indices = [list(groups).index(f) for f in families]
    bootstrap = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42

    def estimate(delta):
        lo, hi = np.quantile(bootstrap @ delta[indices], [0.025, 0.975])
        return dict(delta_meV=float(delta.mean()), low95_meV=float(lo), high95_meV=float(hi),
                    improved_families=int((delta < 0).sum()))

    def model(budget, seed, method):
        return arrays[budget, seed, "Hybrid" if method == "Path-Full" else method]

    checked = rows(args.h4 / "contrasts.csv")
    if len(checked) != 32:
        raise ValueError("Wrong number of archived H4 comparisons")
    for row in checked:
        budget, seed = int(row["budget"]), int(row["seed"])
        delta = model(budget, seed, row["treatment"]) - model(budget, seed, row["control"])
        result = estimate(delta)
        np.testing.assert_allclose([result[k] for k in ("delta_meV", "low95_meV", "high95_meV")],
                                   [float(row[k]) for k in ("delta_meV", "low95_meV", "high95_meV")], rtol=0, atol=1e-9)

    table, family_table = [], []
    for (budget, seed) in ((b, s) for b in (1, 2) for s in (29, 43)):
        path_full = model(budget, seed, "BVSE" if budget == 1 else "Path-Full")
        path_energy = model(budget, seed, "Path-Energy")
        path_half = model(budget, seed, "Path-Downweight")
        replay_full = model(budget, seed, "Replay")
        replay_energy = model(budget, seed, "Replay-Energy")
        pure = model(budget, seed, "Pure_D0")
        deltas = {"replay_force_removal": replay_energy - replay_full,
                  "path_force_removal": path_energy - path_full,
                  "path_force_halving": path_half - path_full,
                  "path_vs_replay_at_full_force": path_full - replay_full,
                  "path_vs_replay_at_matched_energy_only": path_energy - replay_energy,
                  "path_by_force_interaction": (path_energy - path_full) - (replay_energy - replay_full),
                  "path_energy_vs_replay_full": path_energy - replay_full,
                  "path_energy_vs_pure_d0": path_energy - pure,
                  "path_energy_vs_continuation": path_energy - model(budget, seed, "D0-Continuation")}
        for effect, delta in deltas.items():
            table.append(dict(budget=budget, seed=seed, effect=effect, **estimate(delta)))
            family_table.extend(dict(budget=budget, seed=seed, effect=effect, family=f, delta_meV=float(value))
                                for f, value in zip(groups, delta, strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "matched_force_contrasts.csv", table)
    write_csv(args.output / "matched_force_family_contrasts.csv", family_table)
    write_csv(args.output / "h4_contrasts.csv", checked)
    write_csv(args.output / "image_predictions.csv",
              [dict(stage="h4", **row) for row in h4_images] + [dict(stage="force_control", **row) for row in force_images])
    (args.output / "verification.json").write_bytes(encoded(dict(
        h4_models=h4, force_control_models=force, image_scores_recomputed=len(h4_images) + len(force_images),
        h4_contrasts_rechecked=len(checked), reference_sha256=ref_hash)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "reference", "h4", "force", "output"):
        parser.add_argument(name, type=Path)
    report(parser.parse_args())
