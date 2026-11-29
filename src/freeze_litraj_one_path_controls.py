"""Freeze the single-path test where BVSE fusion and its Activation ablation diverge."""

import argparse
from pathlib import Path

from audit_phase_h2_evaluation import rows
from freeze_litraj_offline_trial import policy_choices, policy_inputs, write_trial
from preview_litraj_combined_policy import fusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "soap", "activation", "archive", "base", "preview", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.budget = 1
    pool, keys, candidates, refs, kernels = policy_inputs(args)
    _, choices = policy_choices(args, (1,))
    fixed = {row["method"]: row["first_path"] for row in rows(args.preview)}
    pair = {f"BVSE+{name}": [fusion(pool, keys, candidates, refs, kernel)[0]["path_id"]]
            for name, kernel in kernels.items()}
    planned = {"Random": choices[1]["Random"], "BVSE": choices[1]["BVSE"], **pair}
    if any(paths != [fixed[name]] for name, paths in planned.items()):
        raise ValueError("The archived first choices did not reproduce")
    if len({paths[0] for paths in planned.values()}) != 4:
        raise ValueError("Expected four distinct single paths")
    write_trial(args, pool, planned)


if __name__ == "__main__":
    main()
