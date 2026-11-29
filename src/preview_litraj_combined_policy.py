"""Replay a fixed BVSE and coverage rank fusion on the frozen LiTraj pool."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from audit_phase_h2_evaluation import digest, rows
from freeze_litraj_offline_trial import encoded_json, policy_choices, policy_inputs
from phase_h1_shortlist import write


def fusion(pool, keys, candidates, refs, kernel):
    selected, materials, output = [], set(), []
    for step in (1, 2):
        affordable = [i for i in candidates if pool[keys[i]]["material_id"] not in materials]
        bvse = np.asarray([float(pool[keys[i]]["bvse_eV"]) for i in affordable])
        nearest = kernel[np.ix_(affordable, refs + selected)].max(axis=1)
        bvse_rank, coverage_rank = rankdata(bvse), rankdata(nearest)
        scores = (bvse_rank + coverage_rank) / 2
        index = min(range(len(affordable)), key=lambda j: (scores[j], keys[affordable[j]]))
        chosen = affordable[index]
        selected.append(chosen)
        key = keys[chosen]
        materials.add(pool[key]["material_id"])
        output.append(dict(slot=step, path_id=key, material_id=pool[key]["material_id"],
                           eligible_paths=len(affordable), bvse_eV=float(bvse[index]),
                           nearest_similarity=float(nearest[index]), bvse_rank=float(bvse_rank[index]),
                           coverage_rank=float(coverage_rank[index]), fusion_rank=float(scores[index])))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "soap", "activation", "archived_choices", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pool, keys, candidates, refs, kernels = policy_inputs(args)
    _, by_budget = policy_choices(args, (2,))
    baseline = by_budget[2]
    original = {row["method"]: row["path_ids"].split("|") for row in rows(args.archived_choices)}
    if baseline != original:
        raise ValueError("Replayed choices differ from the frozen two-path archive")
    extra = []
    for method, kernel in kernels.items():
        name = f"BVSE+{method}"
        records = fusion(pool, keys, candidates, refs, kernel)
        baseline[name] = [row["path_id"] for row in records]
        extra.extend(dict(method=name, **row) for row in records)
    picks = [dict(method=method, first_path=paths[0], second_path=paths[1],
                  common_with_SOAP=len(set(paths) & set(baseline["SOAP"])),
                  common_with_BVSE_SOAP=len(set(paths) & set(baseline["BVSE+SOAP"])))
             for method, paths in baseline.items()]
    args.output.mkdir(parents=True)
    write(args.output / "choices.csv", picks)
    write(args.output / "fusion_components.csv", extra)
    report = dict(
        paths=len(candidates), reference_anchors=len(refs), quota_paths=2, one_path_per_material=True,
        fusion_weights={"low_BVSE_rank": 0.5, "low_nearest_similarity_rank": 0.5},
        combined_kernel_weights={"SOAP": 0.5, "Activation": 0.5},
        only_label_free_features=True, original_choices_sha256=digest(args.archived_choices),
        input_sha256={"pool": digest(args.pool / "pool.csv"), "soap": digest(args.soap / "features.npz"),
                      "activation": digest(args.activation / "features.npz")},
        dft_cost_basis="same atom and image count; no measured candidate DFT costs",
    )
    (args.output / "manifest.json").write_bytes(encoded_json(report))
    print(encoded_json(picks).decode(), flush=True)


if __name__ == "__main__":
    main()
