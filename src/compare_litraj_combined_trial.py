"""Compare a completed hybrid arm with the original matched controls."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit_phase_h2_evaluation import rows
from freeze_litraj_offline_trial import encoded_json
from phase_h1_shortlist import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "hybrid", "matching", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    matching = json.loads(args.matching.read_bytes())
    if not matching["pure_and_replay_schedules_identical"]:
        raise ValueError("Hybrid and control schedules were not matched")
    summaries, paths, identities = [], {}, []
    for directory, key in ((args.original, "original_trial_sha256"), (args.hybrid, "hybrid_trial_sha256")):
        score = directory / "score"
        summary = json.loads((score / "summary.json").read_bytes())
        summaries.append(summary)
        for method, arm in summary["models"].items():
            run = directory / f"fits/seed{summary['seed']}" / arm
            identity = json.loads((run / "done.json").read_bytes())["identity"]
            if (identity["trial_sha256"], identity["seed"], identity["steps"]) != (matching[key], summary["seed"], 760):
                raise ValueError(f"Run identity differs for {method}")
            identities.append(identity)
            scored = [row for row in rows(score / "path_scores.csv") if row["method"] == method]
            if len(scored) != 62 or method in paths or len({row["path_id"] for row in scored}) != len(scored):
                raise ValueError(f"Invalid path membership for {method}")
            paths[method] = {row["path_id"]: row for row in scored}
    for key in ("seed", "reference_sha256", "panel_sha256", "inference_precision", "families"):
        if summaries[0][key] != summaries[1][key]:
            raise ValueError(f"Incompatible evaluation field: {key}")
    for key in ("device", "hardware", "threads", "dtype", "steps", "software", "base_sha256", "trainer_sha256"):
        if any(identity[key] != identities[0][key] for identity in identities[1:]):
            raise ValueError(f"Incompatible training field: {key}")
    hybrid, = summaries[1]["models"]
    reference = paths[hybrid]
    family_gains = defaultdict(dict)
    for control in summaries[0]["models"]:
        if set(reference) != set(paths[control]):
            raise ValueError(f"Reference paths differ for {control}")
        differences = defaultdict(list)
        for key, row in reference.items():
            other = paths[control][key]
            if (row["family"], row["DFT_forward_eV"]) != (other["family"], other["DFT_forward_eV"]):
                raise ValueError(f"Reference differs for path {key}")
            differences[row["family"]].append(float(other["absolute_error_meV"]) - float(row["absolute_error_meV"]))
        family_gains[control] = {key: float(np.mean(group)) for key, group in differences.items()}
    families = sorted(family_gains["SOAP"])
    n = len(families)
    if n != 42:
        raise ValueError("Unexpected number of scored families")
    boot = np.random.default_rng(20261128).multinomial(n, np.full(n, 1 / n), size=10000)
    report = {}
    for control, family in family_gains.items():
        values = np.asarray([family[key] for key in families])
        report[control] = dict(gain_meV=float(values.mean()),
                               interval95_meV=np.quantile(boot @ values / n, [.025, .975]).tolist())
    args.output.mkdir(parents=True)
    write(args.output / "family_gains.csv", [dict(family=key, **{name: group[key] for name, group in family_gains.items()})
                                            for key in families])
    summary = dict(policy=hybrid, seed=summaries[1]["seed"], families=n,
                   family_macro_MAE_meV=summaries[0]["mae_meV"] | summaries[1]["mae_meV"],
                   gains=report, shared_replay_schedule=True,
                   uncertainty_scope="Paired family resampling conditional on a single seed.")
    (args.output / "summary.json").write_bytes(encoded_json(summary))
    print(encoded_json(summary).decode(), flush=True)


if __name__ == "__main__":
    main()
