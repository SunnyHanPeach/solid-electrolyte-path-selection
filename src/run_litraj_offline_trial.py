"""Train the frozen LiTraj arms and score them on the fixed FP-DeErr panel."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter
from zipfile import ZipFile

from ase.io import read
import numpy as np
from pymatgen.core import Structure

from audit_phase_b0 import frame_prefix
from audit_phase_h2_evaluation import digest, rows
from audit_public_neb_panel import geometry_hash
from audit_public_neb_reuse import FP_HASH, checked
from freeze_litraj_offline_trial import encoded_json, rows_from_bytes
from phase_h1_shortlist import write
from run_ef import fit, make_graphs
from run_force_weighting import atomic_json, load_bundle
from score_public_neb_pair import initialize_worker, score_seed


def trial_package(base, bundle, receipts):
    smoke = json.loads(receipts.read_bytes())
    if digest(bundle) != smoke["bundle_sha256"]:
        raise ValueError("Trial bundle differs from its smoke-tested hash")
    plan, data = load_bundle(base)
    with ZipFile(bundle) as archive:
        lock = json.loads(archive.read("plan.json"))
        extras = {name: archive.read(name) for name in lock["sha256"]}
    if (plan["training"] != lock["training"] or digest(base) != lock["base_sha256"]
            or lock["path_budget"] not in (1, 2) or lock["trial_steps"] != 710 + 25 * lock["path_budget"]
            or any(sha256(raw).hexdigest() != lock["sha256"][name] for name, raw in extras.items())):
        raise ValueError("Frozen LiTraj inputs changed")
    return plan, data, lock, extras


def configure_torch(torch, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False


def training_identity(args, lock, order, torch):
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else platform.processor()
    return dict(arm=args.arm, seed=args.seed, device=args.device, hardware=hardware, threads=args.threads,
                    dtype="float32", steps=len(order), trial_sha256=digest(args.bundle),
                    base_sha256=lock["base_sha256"], schedule_sha256=sha256(encoded_json(order)).hexdigest(),
                    software={name: version(name) for name in ("torch", "mace-torch", "ase", "numpy", "matscipy")},
                    deterministic=True, tf32=False, trainer_sha256=digest(Path(fit.__code__.co_filename)))


def train(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from mace.calculators import MACECalculator

    started = perf_counter()
    plan, data, lock, extras = trial_package(args.base, args.bundle, args.receipt)
    jobs = json.loads(extras["orders.json"])[str(args.seed)]
    order = jobs[args.arm]
    if len(order) != (710 if args.arm == "pure" else lock["trial_steps"]):
        raise ValueError("Unexpected frozen number of updates")
    configure_torch(torch, args.threads)
    identity = training_identity(args, lock, order, torch)
    folder = args.output / f"seed{args.seed}" / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "done.json"
    weights = folder / "model.pt"
    checkpoint = folder / "restart.pt"
    trace_path = folder / "training.csv"
    if done.is_file():
        record = json.loads(done.read_bytes())
        if (record["identity"] != identity or record["model_sha256"] != digest(weights)
                or record["trace_sha256"] != digest(trace_path)):
            raise ValueError(f"Previously completed fit is inconsistent: {folder}")
        print(json.dumps(record), flush=True)
        return

    def save_progress(network, optimizer, trace, first_energy):
        snapshot = dict(identity=identity, model=network.state_dict(), optimizer=optimizer.state_dict(),
                        trace=trace, first_energy=first_energy, rng_cpu=torch.get_rng_state())
        if args.device == "cuda":
            snapshot["rng_cuda"] = torch.cuda.get_rng_state()
        staged = checkpoint.with_suffix(".partial")
        torch.save(snapshot, staged)
        staged.replace(checkpoint)
        print(f"checkpoint {len(trace)}/{len(order)}", flush=True)

    resume = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.is_file() else None
    if resume is not None and resume["identity"] != identity:
        raise ValueError("Restart is from a different training arm, schedule, or runtime")
    headers = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extras["added_frames.csv"])
    payload = frame_prefix(data["training.xyz"], 278) + extras["added.xyz"]
    images = read(StringIO(payload.decode()), ":", format="extxyz")
    foundation = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=foundation, device=args.device, default_dtype="float32")
    indices = sorted({i for batch in order for i in batch})
    graphs = make_graphs(images, headers, indices, calc)
    print(f"start {args.arm}, seed {args.seed}, {len(graphs)} graphs, {len(order)} updates, "
          f"{len(resume['trace']) if resume else 0} already checkpointed", flush=True)
    model, trace, _, _, _, elapsed = fit(
        calc.models[0], graphs, range(len(headers)), order, plan["training"], args.seed,
        args.device, False, resume=resume, save_progress=save_progress,
    )
    staged = weights.with_suffix(".partial")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, staged)
    staged.replace(weights)
    staged_trace = trace_path.with_suffix(".partial")
    if staged_trace.exists():
        staged_trace = trace_path.with_name(f"training-{sha256(encoded_json(trace)).hexdigest()[:12]}.partial")
    write(staged_trace, trace)
    staged_trace.replace(trace_path)
    record = dict(identity=identity, model_sha256=digest(weights), trace_sha256=digest(trace_path),
                  fit_seconds_this_attempt=elapsed, wall_seconds_this_attempt=perf_counter() - started)
    atomic_json(done, record)
    print(json.dumps(record), flush=True)


def panel_data(panel_path, reference_path):
    expected = "533d2ce16c7c51ccb19b5c9fa45661b4deeb421a33306899dfc496d16d551936"
    if digest(panel_path) != expected:
        raise ValueError("FP-DeErr path roster hash differs")
    panel = {row["path_id"]: row for row in rows(panel_path) if row["use_for_external_scoring"] == "True"}
    source = json.loads(gzip.decompress(checked(reference_path, FP_HASH)))["pathways"]
    if len(panel) != 62 or len({x["screened_framework_family"] for x in panel.values()}) != 42:
        raise ValueError("Incomplete FP-DeErr panel")
    geometries, expected = [], {}
    for key, meta in panel.items():
        images = source[key]["dft_neb_reference"]["images"]
        if (geometry_hash(images) != meta["ordered_DFT_geometry_sha256"]
                or [r["image_index"] for r in images] != list(range(7))):
            raise ValueError(f"Changed path geometries or image order: {key}")
        energies = [float(record["energy_total_eV"]) for record in images]
        expected[key] = max(energies) - energies[0]
        for record in images:
            structure = Structure.from_dict(record["structure"])
            geometries.append((key, record["image_index"], [site.specie.symbol for site in structure],
                               structure.cart_coords, structure.lattice.matrix))
    return panel, geometries, expected


def score(args):
    _, data, lock, _ = trial_package(args.base, args.bundle, args.receipt)
    mapping = {row["method"]: row["arm"] for row in lock["assignments"]}
    arms = {"SOAP": mapping["SOAP"], "SOAP+Activation": mapping["SOAP+Activation"], "Replay": "replay"} if not args.hybrid else {
        "BVSE+SOAP (and BVSE+SOAP+Activation)": mapping["BVSE+SOAP"]
    }
    if args.hybrid and (args.include_baselines or args.pure_control
                        or mapping["BVSE+SOAP"] != mapping["BVSE+SOAP+Activation"]):
        raise ValueError("A shared hybrid arm and the original control bundle are required")
    if args.include_baselines:
        arms.update(Random=mapping["Random"], BVSE=mapping["BVSE"], Pure_D0="pure")
    if args.pure_control:
        arms["Pure_D0"] = "pure"
    weights, identities = {}, {}
    for method, arm in arms.items():
        run = args.runs / f"seed{args.seed}" / arm
        info = json.loads((run / "done.json").read_bytes())
        ident = info["identity"]
        if (ident["trial_sha256"], ident["seed"], ident["arm"], ident["steps"]) != (
                digest(args.bundle), args.seed, arm, 710 if arm == "pure" else lock["trial_steps"]):
            raise ValueError(f"Wrong completed run: {run}")
        identities[method] = ident
        weights[method] = checked(run / "model.pt", info["model_sha256"])
    exemplar = next(iter(identities.values()))
    for name in ("hardware", "device", "threads", "dtype", "software", "trainer_sha256"):
        if any(i[name] != exemplar[name] for i in identities.values()):
            raise ValueError(f"Training protocols differ in {name}")
    panel, geometries, references = panel_data(args.panel, args.reference)
    initialize_worker(data["foundation.model"], geometries, args.threads)
    predictions = score_seed((args.seed, list(weights.items())))
    energies = defaultdict(dict)
    for row in predictions:
        profile = energies[row["arm"], row["path_id"]]
        if row["image"] in profile or not np.isfinite(float(row["energy_eV"])):
            raise ValueError("Duplicate or nonfinite FP prediction")
        profile[row["image"]] = float(row["energy_eV"])
    scored = []
    family_errors = defaultdict(lambda: defaultdict(list))
    for method in arms:
        for key, meta in panel.items():
            series = energies[method, key]
            if set(series) != set(range(7)):
                raise ValueError("Incomplete FP path")
            barrier = max(series.values()) - series[0]
            error = 1000 * abs(barrier - references[key])
            family = meta["screened_framework_family"]
            family_errors[method][family].append(error)
            scored.append(dict(method=method, path_id=key, family=family, predicted_forward_eV=barrier,
                               DFT_forward_eV=references[key], absolute_error_meV=error))
    values = {method: np.array([np.mean(group[f]) for f in sorted(group)]) for method, group in family_errors.items()}
    n = len(next(iter(values.values())))
    gains = {}
    if not args.hybrid:
        bootstrap = np.random.default_rng(20261128).multinomial(n, np.full(n, 1/n), size=10000)
        comparisons = [("SOAP", "SOAP+Activation"), ("Replay", "SOAP+Activation"), ("Replay", "SOAP")]
        if "Pure_D0" in values:
            comparisons.extend(("Pure_D0", method) for method in ("SOAP", "SOAP+Activation", "Replay"))
        for control, method in comparisons:
            difference = values[control] - values[method]
            interval = np.quantile(bootstrap @ difference / n, [.025, .975])
            gains[f"{method} versus {control}"] = dict(mean_meV=float(difference.mean()), interval95_meV=interval.tolist())
    args.output.mkdir(parents=True)
    write(args.output / "image_predictions.csv", predictions)
    write(args.output / "path_scores.csv", scored)
    summary = dict(seed=args.seed, models=arms, paths=len(panel), families=n, reference_sha256=FP_HASH,
                   panel_sha256=digest(args.panel), inference_precision="float64",
                   mae_meV={method: float(v.mean()) for method, v in values.items()}, gains=gains,
                   inference_scope="Fixed archived DFT geometry. Family bootstrap conditional on this seed.")
    (args.output / "summary.json").write_bytes(encoded_json(summary))
    print(json.dumps(summary), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    train_cli, score_cli = commands.add_parser("train"), commands.add_parser("score")
    for command in (train_cli, score_cli):
        for name in ("base", "bundle", "receipt"):
            command.add_argument(name, type=Path)
        command.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
        command.add_argument("--threads", type=int, default=4)
    train_cli.add_argument("output", type=Path)
    train_cli.add_argument("--arm", choices=("pure", "path1", "path2", "path3", "path4", "replay"), required=True)
    train_cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name in ("panel", "reference", "runs", "output"):
        score_cli.add_argument(name, type=Path)
    score_cli.add_argument("--include-baselines", action="store_true")
    score_cli.add_argument("--pure-control", action="store_true")
    score_cli.add_argument("--hybrid", action="store_true")
    args = cli.parse_args()
    {"train": train, "score": score}[args.action](args)


if __name__ == "__main__":
    main()
