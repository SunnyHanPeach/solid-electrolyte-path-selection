"""Lock public LiTraj policy choices and test their protected Path/Replay schedules."""

import argparse
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from ase.io import read
import numpy as np

from analyze_phase_b5_r import aggregates
from audit_phase_h2_evaluation import D0_BUNDLE_SHA256, digest, rows
from audit_phase_b0 import frame_prefix
from audit_signed_barriers import REFERENCE_SHA256
from extract_phase_b5_r_features import D0_SHA
from freeze_b2_overnight_01 import make_orders
from freeze_net_path_panel import csv_bytes
from h2_cost_scenarios import simulate
from phase_a0_geometry import parse_path, validate_sequence
from phase_h1_shortlist import write
from replay_h2_design_freeze import random_order
from run_force_weighting import load_bundle


def encoded_json(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def feature(path, key, pool, checkpoint=None):
    manifest = json.loads((path / "features.json").read_bytes())
    if manifest["checkpoint_sha256"] != checkpoint:
        raise ValueError(f"Wrong checkpoint for {key}")
    expected = {f"{name}_images.xyz": digest(pool / f"{name}_images.xyz")
                for name in ("candidate", "historical", "reference")}
    if manifest["geometry_sha256"] != expected:
        raise ValueError(f"Geometry mismatch for {key}")
    with np.load(path / "features.npz", allow_pickle=False) as values:
        data = values[key]
    if not np.isfinite(data).all() or len(data) != len(manifest["image_index"]):
        raise ValueError(f"Incomplete features for {key}")
    features, ids = aggregates(data, manifest["image_index"])
    return features["mean"], ids


def policy_inputs(args):
    soap, ids = feature(args.soap, "soap_full", args.pool)
    activation, activation_ids = feature(args.activation, "activation_full", args.pool, D0_SHA)
    if ids != activation_ids:
        raise ValueError("Candidate order differs between representations")
    pool = {r["path_id"]: r for r in rows(args.pool / "pool.csv") if r["included"] == "True"}
    keys = [key for _, key in ids]
    candidates = [i for i, (cohort, _) in enumerate(ids) if cohort == "candidate"]
    refs = [i for i, (cohort, _) in enumerate(ids) if cohort == "reference"]
    if {keys[i] for i in candidates} != set(pool) or len(set(keys)) != len(keys) or len(refs) != 50:
        raise ValueError("Frozen candidate or anchor coverage differs")
    soap_kernel, activation_kernel = soap @ soap.T, activation @ activation.T
    kernels = {"SOAP": soap_kernel, "SOAP+Activation": (soap_kernel + activation_kernel) / 2}
    return pool, keys, candidates, refs, kernels


def policy_choices(args, budgets):
    pool, keys, candidates, refs, kernels = policy_inputs(args)
    soap_kernel = kernels["SOAP"]
    methods = {
        "Random": random_order(keys, candidates, "h2-random-01"),
        "BVSE": {i: (float(pool[keys[i]]["bvse_eV"]), keys[i]) for i in candidates},
        "D0 coverage": {i: (float(soap_kernel[i, refs].max()), keys[i]) for i in candidates},
        "SOAP": None, "SOAP+Activation": None,
    }
    return pool, {budget: simulate(candidates, methods, dict.fromkeys(pool, 1), budget, keys, refs, kernels)
                  for budget in budgets}


def freeze(args):
    pool, by_budget = policy_choices(args, (args.budget,))
    write_trial(args, pool, by_budget[args.budget])


def write_trial(args, pool, choices):
    if digest(args.archive) != REFERENCE_SHA256 or digest(args.base) != D0_BUNDLE_SHA256:
        raise ValueError("Wrong official dataset or training bundle")
    if any(len(pick) != args.budget or len({pool[key]["material_id"] for key in pick}) != args.budget
           for pick in choices.values()):
        raise ValueError("Every policy must exhaust the quota using distinct materials")
    selected = sorted({key for pick in choices.values() for key in pick})
    sets = sorted({tuple(sorted(pick)) for pick in choices.values()})
    arms = {keys: f"path{i}" for i, keys in enumerate(sets, 1)}
    assignment = [dict(method=method, path_ids="|".join(pick), arm=arms[tuple(sorted(pick))])
                  for method, pick in choices.items()]

    plan, base = load_bundle(args.base)
    d0 = rows_from_bytes(base["training_frames.csv"])[:278]
    sizes = [int(row["n_atoms"]) for row in d0]
    jobs = {j["seed"]: {"pure": j["jobs"]["pure"]} for j in json.loads(base["jobs.json"])}
    extra = BytesIO()
    index, checks, ids_by_path = [], [], {}
    # Candidate identity is frozen before any relaxed numerical labels enter the bundle.
    with ZipFile(args.archive) as archive:
        for key in selected:
            row = pool[key]
            mover = int(row["moving_li_index"])
            member, checksum, images = parse_path(archive, key, "relaxed", mover)
            if len(images) != 5 or any(validate_sequence(images, mover, "relaxed")[0]):
                raise ValueError(f"Relaxed atom mapping is ambiguous: {key}")
            append = [dict(edge_id=key, material_id=row["material_id"], frame=i, role="candidate",
                           n_atoms=len(image), energy_eV=image.get_potential_energy())
                      for i, image in enumerate(images, 1)]
            ids_by_path[key] = list(range(278 + len(index), 278 + len(index) + 5))
            extra.write(archive.read(member))
            index.extend(append)
            sizes.extend([int(row["atoms"])] * 5)
            checks.append(dict(path_id=key, relaxed_sha256=checksum,
                               init_sha256=row["input_sha256"], atoms=int(row["atoms"]), images=5))
    for keys, arm in arms.items():
        frame_ids = [frame for key in keys for frame in ids_by_path[key]]
        for seed, schedule in jobs.items():
            path, replay = make_orders(schedule["pure"], frame_ids, sizes, seed)
            if schedule.get("replay", replay) != replay:
                raise ValueError("Contrast arms have different matched Replay schedules")
            schedule.update(replay=replay, **{arm: path})
    if sorted(jobs) != [17, 29, 43]:
        raise ValueError("Training seeds differ from frozen B2")

    package = {"added.xyz": extra.getvalue(), "added_frames.csv": csv_bytes(index),
               "orders.json": encoded_json(jobs)}
    lock = dict(
        base_sha256=D0_BUNDLE_SHA256, archive_sha256=REFERENCE_SHA256, seed=list(jobs),
        d0_steps=710, trial_steps=710 + 25 * args.budget, presentations_per_image=5,
        path_budget=args.budget, assignments=assignment,
        labels=checks, candidate_count=len(pool), training=plan["training"],
        cost_basis="equal-size five-image bands; no per-path DFT timing",
        sha256={name: sha256(raw).hexdigest() for name, raw in package.items()},
        soap_features_sha256=digest(args.soap / "features.npz"),
        activation_features_sha256=digest(args.activation / "features.npz"),
        primary_external_panel="FP-DeErr fixed geometries; common screened families",
        sealed_labels_read=0,
    )
    args.output.mkdir(parents=True)
    (args.output / "trial_manifest.json").write_bytes(encoded_json(lock))
    write(args.output / "choices.csv", assignment)
    with ZipFile(args.output / "trial_bundle.zip", "x", compression=ZIP_DEFLATED) as archive:
        for name, raw in package.items():
            archive.writestr(name, raw)
        archive.writestr("plan.json", encoded_json(lock))
    print(json.dumps(assignment), flush=True)


def prefixes(args):
    pool, budgets = policy_choices(args, (1, 2, 3, 4))
    comparisons = [
        dict(equal_size_path_budget=budget, method=method, path_ids="|".join(paths),
             unique_materials=len({pool[path]["material_id"] for path in paths}),
             same_paths_as_SOAP=set(paths) == set(choices["SOAP"]))
        for budget, choices in budgets.items()
        for method, paths in choices.items()
    ]
    write(args.output, comparisons)


def rows_from_bytes(raw):
    import csv

    return list(csv.DictReader(raw.decode().splitlines()))


def smoke(args):
    import torch
    from mace.calculators import MACECalculator
    from run_ef import fit, make_graphs

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    plan, data = load_bundle(args.base)
    with ZipFile(args.bundle) as bundle:
        lock = json.loads(bundle.read("plan.json"))
        extras = {name: bundle.read(name) for name in lock["sha256"]}
    if digest(args.base) != lock["base_sha256"] or any(
            sha256(raw).hexdigest() != lock["sha256"][name] for name, raw in extras.items()):
        raise ValueError("Trial bundle or D0 hash mismatch")
    frames = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extras["added_frames.csv"])
    images = read(StringIO((frame_prefix(data["training.xyz"], 278) + extras["added.xyz"]).decode()),
                  ":", format="extxyz")
    schedule = json.loads(extras["orders.json"])["17"]
    anchor = next(r["arm"] for r in lock["assignments"] if r["method"] in ("SOAP+Activation", "BVSE+SOAP+Activation"))
    orders = {anchor: schedule[anchor], "replay": schedule["replay"]}
    inserted = [i for i, batch in enumerate(orders[anchor]) if any(frame >= 278 for frame in batch)]
    examples = {}
    for i in inserted:
        added = next(frame for frame in orders[anchor][i] if frame >= 278)
        examples.setdefault(frames[added]["edge_id"], i)
    probe = sorted([*examples.values(), *[i for i in inserted if i not in examples.values()][:3 - len(examples)]])
    if len(probe) != 3 or len(examples) != lock.get("path_budget", 1) or len(inserted) != lock["trial_steps"] - 710:
        raise ValueError("Protected insertion schedule is incomplete")
    pairs = {arm: [order[step] for step in probe] for arm, order in orders.items()}
    wanted = sorted({i for values in pairs.values() for batch in values for i in batch})
    start = perf_counter()
    foundation = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=foundation, device="cpu", default_dtype="float32")
    graphs = make_graphs(images, frames, wanted, calc)
    report = []
    for arm, order in pairs.items():
        _, trace, _, grad, _, elapsed = fit(calc.models[0], graphs, list(range(len(frames))), order,
                                          plan["training"], 17, "cpu", True)
        report.append(dict(arm=arm, steps=len(trace), optimizer_trace=trace, force_gradient_max=grad,
                           seconds=elapsed))
    result = dict(state="CPU smoke only", seed=17, torch=torch.__version__, threads=args.threads,
                  arms=report, total_seconds=perf_counter() - start, bundle_sha256=digest(args.bundle))
    args.output.write_bytes(encoded_json(result))
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    command = actions.add_parser("freeze")
    for name in ("pool", "soap", "activation", "archive", "base", "output"):
        command.add_argument(name, type=Path)
    command.add_argument("--budget", type=int, choices=(1, 2), default=1)
    command = actions.add_parser("prefixes")
    for name in ("pool", "soap", "activation", "output"):
        command.add_argument(name, type=Path)
    command = actions.add_parser("smoke")
    for name in ("base", "bundle", "output"):
        command.add_argument(name, type=Path)
    command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    {"freeze": freeze, "prefixes": prefixes, "smoke": smoke}[args.action](args)


if __name__ == "__main__":
    main()
