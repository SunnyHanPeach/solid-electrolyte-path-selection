"""Train the frozen LiTraj arms and score them on the fixed FP-DeErr panel."""

import argparse
from collections import defaultdict
from copy import deepcopy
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
from run_ef import build_batch, fit, make_graphs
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


def train(args, *, order_override=None, added_force_factor=1.0, preflight=False, paired_runtime=None,
          replay_force_steps=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from mace.calculators import MACECalculator

    started = perf_counter()
    plan, data, lock, extras = trial_package(args.base, args.bundle, args.receipt)
    jobs = json.loads(extras["orders.json"])[str(args.seed)]
    order = jobs[args.arm] if order_override is None else order_override
    if len(order) != (710 if args.arm == "pure" else lock["trial_steps"]):
        raise ValueError("Unexpected frozen number of updates")
    configure_torch(torch, args.threads)
    identity = training_identity(args, lock, order, torch)
    if paired_runtime is not None:
        for field in ("hardware", "device", "threads", "dtype", "software", "trainer_sha256",
                      "base_sha256", "deterministic", "tf32"):
            if identity[field] != paired_runtime[field]:
                raise ValueError(f"Training differs from the archived control in {field}")
    if order_override is not None or added_force_factor != 1.0:
        identity.update(added_force_factor=added_force_factor, driver_sha256=digest(Path(__file__)))
    if replay_force_steps is not None:
        if args.arm != "replay" or len(replay_force_steps) != len(order) - 710:
            raise ValueError("Force-masked Replay must change exactly the inserted updates")
        identity["replay_force_steps"] = replay_force_steps
    folder = args.output / f"seed{args.seed}" / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "done.json"
    weights = folder / "model.pt"
    checkpoint = folder / "restart.pt"
    trace_path = folder / "training.csv"
    if done.is_file() and not preflight:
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

    resume = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.is_file() and not preflight else None
    if resume is not None and resume["identity"] != identity:
        raise ValueError("Restart is from a different training arm, schedule, or runtime")
    headers = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extras["added_frames.csv"])
    payload = frame_prefix(data["training.xyz"], 278) + extras["added.xyz"]
    images = read(StringIO(payload.decode()), ":", format="extxyz")
    foundation = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=foundation, device=args.device, default_dtype="float32")
    if preflight:
        graph_batches = [order[replay_force_steps[0] - 1]] if replay_force_steps is not None else [
            next(batch for batch in order if max(batch) >= 278)]
    else:
        graph_batches = order
    indices = sorted({i for batch in graph_batches for i in batch})
    graphs = make_graphs(images, headers, indices, calc)
    added_start, graph_count = 278, len(headers)
    if replay_force_steps is not None:
        steps = [replay_force_steps[0] - 1] if preflight else [step - 1 for step in replay_force_steps]
        # Only the added occurrence receives the mask. The same frame remains unchanged in D0.
        lookup = {frame: len(headers) + i for i, frame in enumerate(sorted({order[i][1] for i in steps}))}
        graphs.update({clone: graphs[source] for source, clone in lookup.items()})
        added_start, graph_count = len(headers), len(headers) + len(lookup)
        order = [batch.copy() for batch in order]
        for i in steps:
            order[i][1] = lookup[order[i][1]]
        if preflight:
            graph_batches = [order[steps[0]]]
    if preflight:
        return verify_added_force_weights(graphs, graph_batches[0], args.device, torch, added_start)
    if added_force_factor != 1.0:
        graphs = with_added_force_factor(graphs, added_force_factor, added_start)
    print(f"start {args.arm}, seed {args.seed}, {len(graphs)} graphs, {len(order)} updates, "
          f"{len(resume['trace']) if resume else 0} already checkpointed", flush=True)
    model, trace, _, _, _, elapsed = fit(
        calc.models[0], graphs, range(graph_count), order, plan["training"], args.seed,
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


def with_added_force_factor(graphs, factor, added_start=278):
    if factor not in (0.0, 0.5, 1.0):
        raise ValueError("Unexpected added-path force coefficient")
    weighted = dict(graphs)
    for index, graph in graphs.items():
        if index >= added_start:
            if graph.forces_weight.numel() != 1 or graph.forces_weight.item() != 1.0:
                raise ValueError("Expected a unit force coefficient on each original path graph")
            weighted[index] = deepcopy(graph)
            weighted[index].forces_weight.mul_(factor)
    return weighted


def verify_added_force_weights(graphs, indices, device, torch, added_start=278):
    from mace.modules.loss import mean_squared_error_forces, weighted_mean_squared_error_energy

    original = build_batch(graphs, indices, device)
    is_added = torch.tensor([i >= added_start for i in indices], device=device)
    atom_mask = torch.repeat_interleave(is_added, original.ptr[1:] - original.ptr[:-1])
    perturbation = torch.where(atom_mask[:, None], 2.0, 1.0).expand_as(original.forces)
    predicted_forces = (original.forces + perturbation).detach().requires_grad_()
    prediction = {"energy": original.energy + 1, "forces": predicted_forces}
    expected_energy = weighted_mean_squared_error_energy(original, prediction)
    full_gradient = torch.autograd.grad(mean_squared_error_forces(original, prediction), predicted_forces)[0]
    receipts = {}
    for factor in (0.0, 0.5, 1.0):
        weighted = with_added_force_factor(graphs, factor, added_start)
        for i in indices:
            if i < added_start:
                torch.testing.assert_close(weighted[i].forces_weight, graphs[i].forces_weight, rtol=0, atol=0)
        batch = build_batch(weighted, indices, device)
        for key in ("energy", "forces", "weight", "energy_weight"):
            torch.testing.assert_close(batch[key], original[key], rtol=0, atol=0)
        scales = torch.where(atom_mask[:, None], factor, 1.0)
        energy = weighted_mean_squared_error_energy(batch, prediction)
        force = mean_squared_error_forces(batch, prediction)
        gradient = torch.autograd.grad(force, predicted_forces)[0]
        torch.testing.assert_close(energy, expected_energy, rtol=0, atol=0)
        torch.testing.assert_close(force, ((original.forces - predicted_forces).square() * scales).mean())
        torch.testing.assert_close(gradient, full_gradient * scales, rtol=0, atol=0)
        receipts[str(factor)] = dict(energy_loss=float(energy), force_loss=float(force.detach()),
                                     d0_force_gradient_norm=float(gradient[~atom_mask].norm()),
                                     added_force_gradient_norm=float(gradient[atom_mask].norm()))
    return dict(indices=indices, atoms_per_graph=(original.ptr[1:] - original.ptr[:-1]).tolist(), factors=receipts)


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


def score(args, *, arm_override=None):
    _, data, lock, _ = trial_package(args.base, args.bundle, args.receipt)
    mapping = {row["method"]: row["arm"] for row in lock["assignments"]}
    if arm_override is not None:
        arms = arm_override
    elif args.hybrid:
        if args.include_baselines or args.pure_control or mapping["BVSE+SOAP"] != mapping["BVSE+SOAP+Activation"]:
            raise ValueError("A shared hybrid arm and the original control bundle are required")
        arms = {"BVSE+SOAP (and BVSE+SOAP+Activation)": mapping["BVSE+SOAP"]}
    else:
        arms = {"SOAP": mapping["SOAP"], "SOAP+Activation": mapping["SOAP+Activation"], "Replay": "replay"}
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
    if not args.hybrid and arm_override is None:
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
