"""Compare late and uniform downweighting at equal added-force dose."""

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
from io import BytesIO, StringIO
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import numpy as np
from ase.io import read

from run_litraj_g1 import (
    configure_torch, digest, encoded_json, fit, frame_prefix, initialize_worker, load_case,
    make_graphs, panel_data, rows_from_bytes, score_seed, trial_package, write,
)


LATE_STEPS = (616, 631, 646, 661, 676, 692, 707, 722, 737, 752)
PREFIX = 595
POLICY_ARMS = ("Path-Full", "Path-Late", "Path-Uniform")
CONTROL_ARMS = ("Pure_D0", "Replay")


def run(args):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from mace.calculators import MACECalculator
    from zipfile import ZipFile

    configure_torch(torch, args.threads)
    protocol = json.loads(args.protocol.read_bytes())
    entry = protocol["seeds"][str(args.seed)]
    if (digest(args.path_bundle), digest(args.restart), digest(args.trace)) != (
        protocol["frozen_path_bundle_sha256"], entry["replay_checkpoint_sha256"], entry["replay_trace_sha256"]
    ):
        raise ValueError("G5 input differs from the frozen cohort")
    config, data, extra, replay, path, insertions, regions, _, _ = load_case(args, torch, portable_cpu=True)
    if len(insertions) != 50 or tuple(insertions)[-10:] != LATE_STEPS:
        raise ValueError("Wrong insertion schedule")
    with ZipFile(args.replay_bundle) as archive:
        pure = json.loads(archive.read("orders.json"))[str(args.seed)]["pure"]
    if len(pure) != 710 or [batch for i, batch in enumerate(path, 1) if i not in insertions] != pure:
        raise ValueError("Unexpected original D0 schedule")
    header = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extra["added_frames.csv"])
    payload = frame_prefix(data["training.xyz"], 278) + extra["added.xyz"]
    atoms = read(StringIO(payload.decode()), ":", format="extxyz")
    foundation = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=foundation, device="cpu", default_dtype="float32")
    indices = sorted({i for batch in path + replay for i in batch})
    graphs = make_graphs(atoms, header, indices, calc)
    args.output.mkdir(parents=True, exist_ok=True)
    shared_path = args.output / "path_full_step595.pt"

    def train(arm, schedule, factors):
        order = deepcopy(schedule)
        copies, next_idx = dict(graphs), len(header)
        aliases = {}
        for step, coefficient in factors.items():
            image = order[step-1][1]
            key = image, coefficient
            if key not in aliases:
                graph = deepcopy(graphs[image])
                if graph.forces_weight.numel() != 1 or graph.forces_weight.item() != 1:
                    raise ValueError("An added path image already has a nonunit force coefficient")
                graph.forces_weight.mul_(coefficient)
                copies[next_idx] = graph
                aliases[key] = next_idx
                next_idx += 1
            order[step-1][1] = aliases[key]
        arm_dir = args.output / arm
        arm_dir.mkdir(exist_ok=True)
        model_path, done_path = arm_dir / "model.pt", arm_dir / "done.json"
        checkpoint = arm_dir / "restart.pt"
        identity = dict(seed=args.seed, arm=arm, steps=len(schedule), factors=factors,
                        path_ids=sorted({row["path"] for row in regions.values()}),
                        inputs_sha256=digest(args.protocol), path_bundle_sha256=digest(args.path_bundle),
                        replay_bundle_sha256=digest(args.replay_bundle), trainer_sha256=digest(Path(fit.__code__.co_filename)),
                        runtime={name: version(name) for name in ("torch", "mace-torch", "ase", "numpy", "matscipy")},
                        platform=platform.platform(), threads=args.threads)
        identity = json.loads(encoded_json(identity))
        if done_path.is_file():
            done = json.loads(done_path.read_bytes())
            if (done["identity"] != identity or done["model_sha256"] != digest(model_path)
                    or done["trace_sha256"] != digest(arm_dir / "training.csv")):
                raise ValueError(f"Previously completed {arm} has a conflicting identity")
            print(f"{arm}: verified existing result", flush=True)
            return
        resume = None
        if checkpoint.is_file():
            resume = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if resume["identity"] != identity:
                raise ValueError("Restart identity changed")
        elif arm == "Path-Late":
            resume = torch.load(shared_path, map_location="cpu", weights_only=True)
            if (len(resume["trace"]), resume["identity"]["seed"], resume["identity"]["arm"],
                resume["identity"]["inputs_sha256"]) != (PREFIX, args.seed, "Path-Full", identity["inputs_sha256"]):
                raise ValueError("Wrong shared prefix")
        start = 0 if resume is None else len(resume["trace"])
        print(f"{arm}: seed {args.seed}, starting from {start} of {len(order)} steps", flush=True)

        def store(network, optimizer, trace, first_energy):
            snapshot = dict(identity=identity, model=network.state_dict(), optimizer=optimizer.state_dict(),
                            trace=trace, first_energy=first_energy, rng_cpu=torch.get_rng_state())
            staged = checkpoint.with_suffix(".partial")
            torch.save(snapshot, staged)
            staged.replace(checkpoint)
            if arm == "Path-Full" and len(trace) == PREFIX:
                from shutil import copyfile

                staged = shared_path.with_suffix(".partial")
                copyfile(checkpoint, staged)
                staged.replace(shared_path)

        model, trace, *_ = fit(calc.models[0], copies, range(next_idx), order, config, args.seed, "cpu",
                              False, resume=resume, save_progress=store)
        staged = model_path.with_suffix(".partial")
        torch.save(model.state_dict(), staged)
        staged.replace(model_path)
        traced = arm_dir / "training.csv"
        if not traced.is_file():
            write(traced, trace)
        done_path.write_bytes(encoded_json(dict(identity=identity, model_sha256=digest(model_path),
                                               trace_sha256=digest(traced))))
        print(f"{arm}: complete", flush=True)

    if args.action == "paired":
        train("Path-Full", path, {})
        train("Path-Late", path, dict.fromkeys(LATE_STEPS, 0.0))
    elif args.action == "uniform":
        train("Path-Uniform", path, dict.fromkeys(insertions, 0.8))
    elif args.action == "pure":
        train("Pure_D0", pure, {})
    else:
        train("Replay", replay, {})


def score(args):
    _, data, _, _ = trial_package(args.base, args.path_bundle, args.path_smoke)
    panel, geometry, truth = panel_data(args.panel, args.reference)
    arms = CONTROL_ARMS if args.action == "score-controls" else POLICY_ARMS
    initialize_worker(data["foundation.model"], geometry, args.threads)
    models = []
    for arm in arms:
        folder = args.output / arm
        receipt = json.loads((folder / "done.json").read_bytes())
        path = folder / "model.pt"
        if receipt["identity"]["seed"] != args.seed or receipt["identity"]["arm"] != arm or (
            digest(path) != receipt["model_sha256"]
        ):
            raise ValueError("Wrong G5 model identity")
        models.append((arm, path.read_bytes()))
    predictions = score_seed((args.seed, models))
    curves = defaultdict(dict)
    for row in predictions:
        key = row["arm"], row["path_id"]
        if row["image"] in curves[key]:
            raise ValueError("Duplicate model score")
        curves[key][row["image"]] = row["energy_eV"]
    paths = []
    for arm in arms:
        for path, meta in panel.items():
            curve = curves[arm, path]
            if set(curve) != set(range(7)):
                raise ValueError("Incomplete predicted energy profile")
            barrier = max(curve.values()) - curve[0]
            paths.append(dict(seed=args.seed, arm=arm, path_id=path, family=meta["screened_framework_family"],
                              barrier_eV=barrier, reference_eV=truth[path], error_meV=1000*abs(barrier-truth[path])))
    folder = args.output / args.action
    folder.mkdir(exist_ok=True)
    write(folder / "image_predictions.csv", predictions)
    write(folder / "path_scores.csv", paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("paired", "uniform", "pure", "replay", "score", "score-controls"))
    for name in ("protocol", "base", "path_bundle", "path_smoke", "replay_bundle", "replay_smoke", "restart",
                 "trace", "panel", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(29, 43))
    parser.add_argument("--threads", default=4, type=int)
    parser.set_defaults(budget=2)
    args = parser.parse_args()
    (score if args.action.startswith("score") else run)(args)
