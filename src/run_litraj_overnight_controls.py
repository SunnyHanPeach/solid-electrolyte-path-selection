"""Run missing paired baselines in four process slots and score the new fits."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np

from audit_phase_h2_evaluation import digest, rows
from audit_public_neb_reuse import checked
from freeze_litraj_offline_trial import encoded_json
from phase_h1_shortlist import write
from run_force_weighting import atomic_json
from run_litraj_offline_trial import panel_data, trial_package
from score_public_neb_pair import initialize_worker, score_seed


def wait_for_primary(root, deadline):
    marker = root / "status.txt"
    while time.time() < deadline:
        if marker.is_file():
            receipt = dict(line.split("=", 1) for line in marker.read_text().splitlines() if "=" in line)
            if "exit" in receipt:
                if receipt["exit"] != "0" or receipt.get("stage") != "three_seed_review":
                    raise ValueError("Seed 43 primary queue did not complete")
                return
        time.sleep(20)
    raise TimeoutError("Primary seed did not finish within the overnight window")


def plan(bundles):
    choices = {}
    for quota, (bundle, _) in bundles.items():
        with ZipFile(bundle) as archive:
            locked = json.loads(archive.read("plan.json"))
        choices[quota] = {row["method"]: row["arm"] for row in locked["assignments"]}
        choices[quota].update(Pure_D0="pure", Replay="replay")

    def job(quota, seed, method):
        alias = "BVSE+SOAP" if quota == "hybrid" else method
        return dict(bundle=quota, budget=1 if quota == "one" else 2, seed=seed,
                    method=method, arm=choices[quota][alias])

    return [
        [job("two", 29, method) for method in ("Random", "BVSE", "Pure_D0")] + [job("hybrid", 43, "Hybrid")],
        [job("two", 43, method) for method in ("Random", "BVSE")]
        + [job("one", 29, method) for method in ("Replay", "BVSE+SOAP")],
        [job("one", 29, method) for method in ("BVSE+SOAP+Activation", "Random", "BVSE")]
        + [job("one", 43, "Replay")],
        [job("one", 43, method) for method in ("BVSE+SOAP", "BVSE+SOAP+Activation", "Random", "BVSE")],
    ]


def get_done(root, task):
    directory = root / f"fits_{task['bundle']}" / f"seed{task['seed']}" / task["arm"]
    info = json.loads((directory / "done.json").read_bytes())
    if digest(directory / "model.pt") != info["model_sha256"] or digest(directory / "training.csv") != info["trace_sha256"]:
        raise ValueError(f"Corrupt completed fit: {directory}")
    return info, directory / "model.pt"


def run_wave(root, source, base, bundles, tasks):
    jobs = []
    try:
        for task in tasks:
            label = f"{task['bundle']}_seed{task['seed']}_{task['arm']}"
            bundle, smoke = bundles[task["bundle"]]
            cmd = [sys.executable, "-u", str(source), "train", str(base), str(bundle), str(smoke),
                   str(root / f"fits_{task['bundle']}"), "--arm", task["arm"], "--seed", str(task["seed"]),
                   "--threads", "2", "--device", "cpu"]
            with (root / f"{label}.log").open("ab") as log:
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                jobs.append((task, process))
    finally:
        failed = [(task, process.pid) for task, process in jobs if process.wait() != 0]
    problem = [task for task, _ in failed]
    finished = [task for task, process in jobs if process.returncode == 0]
    for task in finished:
        get_done(root, task)
    return finished, problem


def score_fits(args, bundles, completed, prior):
    base = args.seed29 / "base.zip"
    panel_path = args.seed29 / "results/public_neb_panel/panel_paths.csv"
    ref_path = args.seed29 / "fp_reference.json.gz"
    panel, geometries, references = panel_data(panel_path, ref_path)
    _, data, _, _ = trial_package(base, *bundles["two"])
    software = prior["identity"]
    hashes = {key: digest(spec[0]) for key, spec in bundles.items()}
    initialize_worker(data["foundation.model"], geometries, 4)
    predicted, scored = [], []
    for task in completed:
        info, checkpoint = get_done(args.output, task)
        ident = info["identity"]
        steps = 710 if task["method"] == "Pure_D0" else 710 + 25 * task["budget"]
        if (ident["seed"], ident["arm"], ident["trial_sha256"], ident["steps"]) != (
                task["seed"], task["arm"], hashes[task["bundle"]], steps):
            raise ValueError(f"Wrong done identity: {task}")
        if any(ident[k] != software[k] for k in ("hardware", "device", "threads", "dtype", "software",
                                                "trainer_sha256", "base_sha256")):
            raise ValueError("Training environment differs from the cloud paired controls")
        points = score_seed((task["seed"], [(task["method"], checked(checkpoint, info["model_sha256"]))]))
        curve = defaultdict(dict)
        for row in points:
            curve[row["path_id"]][row["image"]] = row["energy_eV"]
        predicted.extend(dict(row, budget=task["budget"]) for row in points)
        if set(curve) != set(panel) or any(set(profile) != set(range(7)) for profile in curve.values()):
            raise ValueError("The FP-DeErr images do not form complete paths")
        for key, profile in curve.items():
            barrier = max(profile.values()) - profile[0]
            scored.append(dict(budget=task["budget"], seed=task["seed"], method=task["method"], path_id=key,
                               family=panel[key]["screened_framework_family"], predicted_forward_eV=barrier,
                               DFT_forward_eV=references[key], absolute_error_meV=1000*abs(barrier-references[key]),
                               origin="overnight_fit"))
    return predicted, scored


def merge_scores(args, scored):
    checks = ("seed", "paths", "families", "panel_sha256", "reference_sha256", "inference_precision")
    reference = json.loads((args.seed29 / "score/summary.json").read_bytes())
    for seed, directory, hybrid in ((29, args.seed29, False), (43, args.seed43, False),
                                     (29, args.hybrid, True)):
        summary = json.loads((directory / "score/summary.json").read_bytes())
        if summary["seed"] != seed or any(summary[k] != reference[k] for k in checks[1:]):
            raise ValueError("One of the prior controls uses a different evaluation panel")
        for row in rows(directory / "score/path_scores.csv"):
            method = "Hybrid" if hybrid else row["method"]
            scored.append(dict(budget=2, seed=seed, **{k: row[k] for k in row if k != "method"},
                               method=method, origin="prior_cloud_fit"))
    controls = [dict(row, budget=1, origin="shared_710_step_control") for row in scored if row["method"] == "Pure_D0"]
    scored.extend(controls)


def paired(scored):
    by_case = defaultdict(dict)
    references = {}
    for row in scored:
        case = row["budget"], row["seed"], row["method"]
        key = row["path_id"]
        ref = row["family"], float(row["DFT_forward_eV"])
        if references.setdefault(key, ref) != ref or key in by_case[case]:
            raise ValueError(f"Duplicate score or mismatch for {key}")
        by_case[case][key] = float(row["absolute_error_meV"])
    families = sorted({family for family, _ in references.values()})
    if len(families) != 42 or len(references) != 62:
        raise ValueError("Incomplete score coverage")
    n = len(families)
    bootstrap = np.random.default_rng(20261128).multinomial(n, np.full(n, 1/n), size=10000)
    values = {}
    for case, scores in by_case.items():
        if set(scores) != set(references):
            raise ValueError(f"Missing held-out paths: {case}")
        values[case] = np.array([np.mean([scores[k] for k, (group, _) in references.items() if group == family])
                                 for family in families])
    summary = []
    primary = {1: ("BVSE+SOAP+Activation", "BVSE+SOAP"), 2: ("SOAP+Activation", "SOAP", "Hybrid")}
    for (budget, seed, target), outcome in values.items():
        if target not in primary[budget]:
            continue
        for baseline in ("Pure_D0", "Replay", "Random", "BVSE", "SOAP" if budget == 2 else "BVSE+SOAP"):
            key = budget, seed, baseline
            if baseline == target or key not in values:
                continue
            delta = values[key] - outcome
            lo, hi = np.quantile(bootstrap @ delta/n, [.025, .975])
            summary.append(dict(budget=budget, seed=seed, method=target, baseline=baseline,
                                model_MAE_meV=float(outcome.mean()), baseline_MAE_meV=float(values[key].mean()),
                                gain_meV=float(delta.mean()), low95_meV=float(lo), high95_meV=float(hi)))
    return summary


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("seed29", "seed43", "hybrid", "one_path", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--deadline", required=True)
    args = cli.parse_args()
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    args.output.mkdir(parents=True)
    status = args.output / "status.json"
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    bundles = {"two": (args.seed29 / "trial.zip", args.seed29 / "smoke.json"),
               "hybrid": (args.hybrid / "trial_bundle.zip", args.hybrid / "smoke.json"),
               "one": (args.one_path / "trial_bundle.zip", args.one_path / "smoke.json")}
    waves = plan(bundles)
    completed, deferred, elapsed, failed = [], [], [], []
    atomic_json(status, dict(stage="waiting_for_seed43", timestamp=now(), scheduled=waves, deadline=args.deadline))
    wait_for_primary(args.seed43, deadline)
    prior = json.loads((args.seed29 / "fits/seed29/path3/done.json").read_bytes())
    startup_s = max(json.loads(path.read_bytes())["wall_seconds_this_attempt"]
                    for path in (args.seed43 / "fits/seed43").glob("*/done.json"))
    for index, original_wave in enumerate(waves, 1):
        wave = list(original_wave)
        limit = max([startup_s, *elapsed[-2:]]) * 1.05
        if index == 3 and time.time() + 2*limit + 155*16 + 180 > deadline:
            deferred.extend(wave[-1:] + waves[-1])
            wave = wave[:-1]
        if index == 4 and deferred:
            break
        if time.time() + limit + 155*(len(completed)+len(wave)) + 180 > deadline:
            deferred.extend(task for group in waves[index-1:] for task in group if task not in deferred)
            break
        atomic_json(status, dict(stage="training", wave=index, tasks=wave, timestamp=now(),
                                 completed=completed, deferred=deferred))
        started = time.perf_counter()
        source = Path(__file__).with_name("run_litraj_offline_trial.py")
        base = args.seed29 / "base.zip"
        finished, issues = run_wave(args.output, source, base, bundles, wave)
        if issues and time.time() + limit + 155*(len(completed)+len(wave)) + 180 <= deadline:
            rescued, issues = run_wave(args.output, source, base, bundles, issues)
            finished.extend(rescued)
        elapsed.append(time.perf_counter()-started)
        completed.extend(finished)
        failed.extend(issues)
    atomic_json(status, dict(stage="scoring", timestamp=now(), completed=completed, deferred=deferred, failed=failed))
    if completed:
        image, scores = score_fits(args, bundles, completed, prior)
        merge_scores(args, scores)
        write(args.output / "image_predictions.csv", image)
        write(args.output / "path_scores.csv", scores)
        write(args.output / "paired_gains.csv", paired(scores))
    summary = dict(stage="complete", timestamp=now(), completed=completed, deferred=deferred, failed=failed,
                   wave_training_seconds=elapsed, deadline=args.deadline)
    atomic_json(status, summary)
    (args.output / "completion.json").write_bytes(encoded_json(summary))


if __name__ == "__main__":
    main()
