"""Aggregate the frozen LiTraj policy contrast over three fixed paired seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit_phase_h2_evaluation import rows
from freeze_litraj_offline_trial import encoded_json
from phase_h1_shortlist import write


def load_score(path, seed):
    meta = json.loads((path / "summary.json").read_bytes())
    if (meta["seed"], meta["paths"], meta["families"], meta["inference_precision"]) != (seed, 62, 42, "float64"):
        raise ValueError("Score does not match the frozen protocol")
    by_method = defaultdict(dict)
    references = {}
    for row in rows(path / "path_scores.csv"):
        method, key = row["method"], row["path_id"]
        truth = row["family"], float(row["DFT_forward_eV"])
        if key in by_method[method] or references.setdefault(key, truth) != truth:
            raise ValueError(f"Repeated path or incompatible reference: {key}")
        error = float(row["absolute_error_meV"])
        if not np.isfinite(error):
            raise ValueError("Missing finite error")
        by_method[method][key] = error
    if len(references) != 62 or any(values.keys() != references.keys() for values in by_method.values()):
        raise ValueError("Changed external evaluation roster")
    anchors = defaultdict(list)
    for key, (family, _) in references.items():
        anchors[family].append(key)
    if len(anchors) != 42:
        raise ValueError("Changed family segmentation")
    averaged = {method: np.array([np.mean([errors[key] for key in anchors[name]]) for name in sorted(anchors)])
                for method, errors in by_method.items()}
    for method, values in averaged.items():
        np.testing.assert_allclose(values.mean(), meta["mae_meV"][method], rtol=0, atol=1e-9)
    return meta, references, sorted(anchors), averaged


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("seed17", "seed29", "seed43", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    seeds = (17, 29, 43)
    scored = [load_score(path, seed) for seed, path in zip(seeds, (args.seed17, args.seed29, args.seed43))]
    meta, refs, families, _ = scored[0]
    for info, reference, family, _ in scored[1:]:
        if (reference != refs or family != families or any(
                info[key] != meta[key] for key in ("panel_sha256", "reference_sha256"))):
            raise ValueError("The three experiments have different evaluation panels")
    n = len(families)
    bootstrap = np.random.default_rng(20261128).multinomial(n, np.full(n, 1/n), size=10000)
    margin = 0.25
    comparisons = (("SOAP", "SOAP+Activation"), ("Replay", "SOAP+Activation"), ("Replay", "SOAP"))
    summary, table = {}, []
    for control, target in comparisons:
        matrix = np.asarray([arm[control] - arm[target] for _, _, _, arm in scored])
        family_mean = matrix.mean(axis=0)
        lo, hi = np.quantile(bootstrap @ family_mean / n, [.025, .975])
        name = f"{target} versus {control}"
        seed_gains = matrix.mean(axis=1)
        summary[name] = dict(mean_meV=float(family_mean.mean()), interval95_meV=[float(lo), float(hi)],
                             by_seed_meV=dict(zip(seeds, seed_gains.tolist())),
                             passes_improvement_gate=bool(lo > margin and np.all(seed_gains > 0)))
        table.extend(dict(contrast=name, family=family, mean_gain_meV=float(family_mean[i]),
                          **{f"seed{seed}_gain_meV": float(matrix[j, i]) for j, seed in enumerate(seeds)})
                     for i, family in enumerate(families))
    absolute = {name: data for name, data in scored[-1][0]["gains"].items() if name.endswith(" versus Pure_D0")}
    if len(absolute) != 3:
        raise ValueError("Seed 43 did not evaluate the matched-run pure D0 control")
    result = dict(seeds=seeds, paths=len(refs), families=n, predeclared_margin_meV=margin,
                  paired_gains=summary, absolute_gains_seed43=absolute,
                  groups="Family bootstrap conditional on three fixed paired seeds.",
                  provenance="Seed 17 changed CPU environments for all arms at the common step 455. Seeds 29 and 43 are cloud CPU.",
                  scope="Public same-size path budget and fixed DFT reference geometries.")
    args.output.mkdir(parents=True)
    write(args.output / "family_gains.csv", table)
    (args.output / "summary.json").write_bytes(encoded_json(result))
    print(encoded_json(result).decode(), flush=True)


if __name__ == "__main__":
    main()
