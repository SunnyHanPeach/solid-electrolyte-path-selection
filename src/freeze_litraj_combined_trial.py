"""Freeze the shared BVSE-hybrid arm and verify its Replay against the original trial."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from audit_phase_h2_evaluation import digest, rows
from freeze_litraj_offline_trial import encoded_json, policy_inputs, write_trial
from preview_litraj_combined_policy import fusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "soap", "activation", "archive", "base", "preview", "original_trial", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.budget = 2
    pool, keys, candidates, refs, kernels = policy_inputs(args)
    frozen = {r["method"]: [r["first_path"], r["second_path"]] for r in rows(args.preview)}
    choices = {f"BVSE+{name}": [r["path_id"] for r in fusion(pool, keys, candidates, refs, kernel)]
               for name, kernel in kernels.items()}
    if any(paths != frozen[name] for name, paths in choices.items()):
        raise ValueError("The stored combined preview is not reproducible")
    if len({tuple(sorted(paths)) for paths in choices.values()}) != 1:
        raise ValueError("The two fusion policies no longer share a training arm")
    write_trial(args, pool, choices)
    with ZipFile(args.original_trial) as original, ZipFile(args.output / "trial_bundle.zip") as new:
        old_plan = json.loads(original.read("plan.json"))
        new_plan = json.loads(new.read("plan.json"))
        for name in ("trial_steps", "base_sha256", "path_budget", "seed", "training"):
            if old_plan[name] != new_plan[name]:
                raise ValueError(f"Incompatible trial field: {name}")
        old_jobs = json.loads(original.read("orders.json"))
        new_jobs = json.loads(new.read("orders.json"))
        for seed in old_jobs:
            for arm in ("pure", "replay"):
                if old_jobs[seed][arm] != new_jobs[seed][arm]:
                    raise ValueError(f"{arm} history changed for seed {seed}")
    (args.output / "matching_protocol.json").write_bytes(encoded_json(dict(
        original_trial_sha256=digest(args.original_trial), hybrid_trial_sha256=digest(args.output / "trial_bundle.zip"),
        pure_and_replay_schedules_identical=True, seeds=[int(seed) for seed in new_jobs],
        same_combined_paths=True, preview_sha256=digest(args.preview),
    )))


if __name__ == "__main__":
    main()
