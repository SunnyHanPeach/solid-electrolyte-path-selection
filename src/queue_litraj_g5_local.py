"""Run the equal-dose G5 test and validate reuse of historical controls."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from audit_litraj_training_effects import write_csv


SEEDS = (29, 43)
MARGIN = 0.25
PORTABLE_MARGIN = 0.05


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_scores(fresh, archived, seed, local_controls=None):
    prior = [r for r in archived if int(r["seed"]) == seed and int(r["budget"]) == 2
             and r["method"] in ("Pure_D0", "Replay", "Hybrid")]
    reference = {}
    scores = defaultdict(dict)
    for r in prior:
        p = r["path_id"]
        key = r["family"], float(r["DFT_forward_eV"])
        if reference.setdefault(p, key) != key:
            raise ValueError("Changing family or DFT labels")
        name = "Cloud-Full" if r["method"] == "Hybrid" else r["method"]
        scores[name][p] = 1000*abs(float(r["predicted_forward_eV"])-key[1])
    if local_controls is not None:
        scores["Pure_D0"].clear()
        scores["Replay"].clear()
    for r in [*fresh, *(local_controls or [])]:
        name, p = r["arm"], r["path_id"]
        family, dft = reference[p]
        if int(r["seed"]) != seed or (r["family"], float(r["reference_eV"])) != (family, dft) or p in scores[name]:
            raise ValueError("Wrong or duplicated local score")
        scores[name][p] = 1000*abs(float(r["barrier_eV"])-dft)
    families = defaultdict(list)
    for path, (family, _) in reference.items():
        families[family].append(path)
    expected = {"Path-Full", "Path-Late", "Path-Uniform", "Pure_D0", "Replay", "Cloud-Full"}
    if (len(reference), len(families), set(scores)) != (62, 42, expected) or (
        any(cases.keys() != reference.keys() for cases in scores.values())
    ):
        raise ValueError("Incomplete matched controls")
    names = sorted(families)
    values = {arm: np.array([np.mean([by_path[p] for p in families[f]]) for f in names])
              for arm, by_path in scores.items()}
    return names, values


def interval(draws, changes):
    return np.quantile(draws @ changes, [.025, .975])


def run(args):
    root = Path(__file__).resolve().parents[1]
    bundle = args.offline / "combined_budget2"
    replay = args.offline / "trial_budget2"
    protocol = root / "results/phase_g2_litraj/frozen_batches.json"
    prior = rows(root / "results/phase_h3_litraj_offline/outcome_20261130/overnight/path_scores.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(str(p) for p in (root / "src", *args.package_path)),
               LITRAJ_G5_APPEND_PATHS=json.dumps([str(p) for p in args.append_package_path]),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads))
    bootstrap = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42

    def log(*items):
        with (args.output / "progress.log").open("a", encoding="utf-8") as out:
            print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *items, file=out, flush=True)

    def launch(seed, action):
        source = args.inputs / ("litraj-offline-seed29-20261129" if seed == 29
                                else "litraj-offline-seed43-20261130") / "fits" / f"seed{seed}" / "replay"
        out = args.output / f"seed{seed}"
        out.mkdir(exist_ok=True)
        setup = ("import json,os,runpy,sys; sys.path.extend(json.loads(os.environ['LITRAJ_G5_APPEND_PATHS']));"
                 "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
        command = [sys.executable, "-u", "-c", setup, str(root / "src/run_litraj_g5.py"), action,
                   str(protocol), str(args.base), str(bundle / "trial_bundle.zip"), str(bundle / "smoke.json"),
                   str(replay / "trial_bundle.zip"), str(replay / "smoke.json"), str(source / "restart.pt"),
                   str(source / "training.csv"), str(root / "results/public_neb_panel/panel_paths.csv"),
                   str(args.reference), str(out), "--seed", str(seed), "--threads", str(args.threads)]
        log("start", seed, action)
        with (out / f"{action}.log").open("ab") as stream:
            return subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)

    def wait_jobs(pairs):
        processes = [launch(seed, action) for seed, action in pairs]
        exits = [p.wait() for p in processes]
        if any(exits):
            raise RuntimeError(f"G5 stage failed: {pairs}, exit codes {exits}")
        for seed, action in pairs:
            log("done", seed, action)

    success = False
    try:
        for seed in SEEDS:
            wait_jobs([(seed, "paired"), (seed, "uniform")])
        wait_jobs([(seed, "score") for seed in SEEDS])
        report, families_out, provenance = [], [], {}
        for seed in SEEDS:
            folder = args.output / f"seed{seed}"
            partial = rows(folder / "score/path_scores.csv")
            families, values = read_scores(partial, prior, seed)
            full_gap = float(np.abs(values["Path-Full"]-values["Cloud-Full"]).max())
            low95, _ = interval(bootstrap, values["Pure_D0"] - values["Path-Late"])
            native_controls = full_gap > PORTABLE_MARGIN or abs(low95-MARGIN) <= PORTABLE_MARGIN
            if native_controls:
                log("rerun controls on local CPU", seed, "max family gap", full_gap, "archived absolute lower95", float(low95))
                wait_jobs([(seed, "pure"), (seed, "replay")])
                wait_jobs([(seed, "score-controls")])
                families, values = read_scores(partial, prior, seed, rows(folder / "score-controls/path_scores.csv"))
            provenance[str(seed)] = dict(max_abs_local_cloud_full_family_MAE_gap_meV=full_gap,
                                         controls="local" if native_controls else "archived-cloud")
            comparisons = (("Path-Uniform", "Path-Late"), ("Path-Full", "Path-Late"),
                           ("Path-Full", "Path-Uniform"), ("Pure_D0", "Path-Late"), ("Replay", "Path-Late"),
                           ("Pure_D0", "Path-Uniform"), ("Replay", "Path-Uniform"))
            for control, treatment in comparisons:
                gain = values[control] - values[treatment]
                lo, hi = interval(bootstrap, gain)
                common = dict(seed=seed, control=control, treatment=treatment)
                report.append(dict(common, improvement_meV=float(gain.mean()), low95_meV=float(lo), high95_meV=float(hi),
                                   control_MAE_meV=float(values[control].mean()),
                                   treatment_MAE_meV=float(values[treatment].mean())))
                families_out.extend(dict(common, family=f, improvement_meV=float(d))
                                    for f, d in zip(families, gain, strict=True))
        write_csv(args.output / "contrasts.csv", report)
        write_csv(args.output / "family_contrasts.csv", families_out)
        (args.output / "control_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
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
    run(parser.parse_args())
