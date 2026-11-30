"""Run both seeds for the matched G2, G3 or G4 controls on Windows CPU."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_smoke(local, cloud, receipt):
    actual = rows(local / "image_predictions.csv")
    expected = rows(cloud / "image_predictions.csv")
    if len(actual) != 35 or len(expected) != len(actual):
        raise ValueError("Smoke image coverage differs")
    keys = ("stage", "path_id", "image", "arm", "seed")
    left = {tuple(r[k] for k in keys): float(r["energy_eV"]) for r in actual}
    right = {tuple(r[k] for k in keys): float(r["energy_eV"]) for r in expected}
    if left.keys() != right.keys() or len(left) != 35:
        raise ValueError("Local and cloud smoke scored different image or arm IDs")
    # Per-arm relative profiles remove the constant model energy offset.
    by_arm = {}
    for key, result in left.items():
        zero = (key[0], key[1], "0", key[3], key[4])
        error = 1000 * abs((result-left[zero]) - (right[key]-right[zero]))
        if not math.isfinite(error):
            raise ValueError("Nonfinite relative energy")
        by_arm[key[3]] = max(error, by_arm.get(key[3], 0.0))
    interaction = lambda path: float(rows(path / "contrasts.csv")[0]["mean_meV"])
    delta = abs(interaction(local) - interaction(cloud))
    if max(*by_arm.values(), delta) > 0.01:
        raise ValueError("Local−cloud smoke discrepancy exceeds 0.01 meV")
    receipt.write_text(json.dumps(dict(relative_image_max_meV_by_arm=by_arm,
                         local_interaction_meV=interaction(local), cloud_interaction_meV=interaction(cloud),
                         interaction_difference_meV=delta, tolerance_meV=0.01), indent=2) + "\n", encoding="utf-8")


def run(args):
    root = Path(__file__).resolve().parents[1]
    bundle = args.offline / "combined_budget2"
    replay = args.offline / "trial_budget2"
    outcome = args.output
    crossover = args.g2_results is not None
    if crossover and not (args.g2_results / "progress.log").read_text().strip().endswith("complete"):
        raise ValueError("G3 needs the completed local G2 reference")
    outcome.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    package_paths = [str(path) for path in (root / "src", *args.package_path)]
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(package_paths),
               LITRAJ_G2_APPEND_PATHS=json.dumps([str(path) for path in args.append_package_path]),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads))

    def log(*items):
        when = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with (outcome / "progress.log").open("a", encoding="utf-8") as out:
            print(when, *items, file=out, flush=True)

    def launch(action, seed, smoke=False):
        source = args.inputs / ("litraj-offline-seed29-20261129" if seed == 29
                                else "litraj-offline-seed43-20261130") / "fits" / f"seed{seed}" / "replay"
        destination = outcome / ("smoke" if smoke else f"seed{seed}")
        destination.mkdir(exist_ok=True)
        bootstrap = ("import json,os,runpy,sys;"
                     "sys.path.extend(json.loads(os.environ['LITRAJ_G2_APPEND_PATHS']));"
                     "sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')")
        script = "run_litraj_g4.py" if args.late_window else "run_litraj_g3.py" if crossover else "run_litraj_g2.py"
        command = [sys.executable, "-u", "-c", bootstrap, str(root / "src" / script), action,
                   str(root / "results/phase_g2_litraj/frozen_batches.json"), str(args.base),
                   str(bundle / "trial_bundle.zip"), str(bundle / "smoke.json"),
                   str(replay / "trial_bundle.zip"), str(replay / "smoke.json"),
                   str(source / "restart.pt"), str(source / "training.csv"),
                   str(root / "results/public_neb_panel/panel_paths.csv"), str(args.reference), str(destination),
                   "--seed", str(seed), "--threads", str(args.threads), "--portable-cpu"]
        if smoke:
            command.append("--smoke")
        if crossover:
            command.extend(("--previous", str(args.g2_results)))
        log("smoke" if smoke else "full", action, "started", seed)
        with (destination / f"{action}.log").open("ab") as stream:
            return subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)

    success = False
    try:
        check = outcome / "smoke_comparison.json"
        if not (crossover or args.late_window) and not check.exists():
            for action in ("probe", "score"):
                if launch(action, 29, smoke=True).wait():
                    raise RuntimeError(f"Portable {action} smoke failed")
            verify_smoke(outcome / "smoke", args.inputs / "litraj-g2-20261130/smoke", check)
            log("local/cloud smoke passed")
        for action in ("probe", "score"):
            children = [launch(action, seed) for seed in (29, 43)]
            if any([child.wait() for child in children]):
                raise RuntimeError(f"Full {action} failed")
            log("full", action, "done for both seeds")
        success = True
    finally:
        log("complete" if success else "failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("offline", "inputs", "base", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--package-path", action="append", type=Path, default=[])
    parser.add_argument("--append-package-path", action="append", type=Path, default=[])
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--g2-results", type=Path)
    experiment.add_argument("--late-window", action="store_true")
    run(parser.parse_args())
