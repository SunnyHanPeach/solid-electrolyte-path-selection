"""Test whether two late path-force insertions persist through paired D0 training."""

import argparse
from collections import defaultdict
from copy import deepcopy
from io import BytesIO, StringIO
import json
import os
from pathlib import Path

from ase.io import read
import numpy as np

from run_litraj_g1 import (
    configure_torch, digest, encoded_json, fit, frame_prefix, initialize_worker, load_case,
    make_graphs, panel_data, rows_from_bytes, score_seed, trial_package, verify_trace, write,
)


ARMS = ("Path-Full", "Path-Energy", "Replay-Full", "Replay-Energy")
START, END = 735, 760
INSERTIONS = (737, 752)
MILESTONES = (737, 751, 752, 760)


def probe(args):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from mace.calculators import MACECalculator

    configure_torch(torch, args.threads)
    protocol = json.loads(args.protocol.read_bytes())
    entry = protocol["seeds"][str(args.seed)]
    if (digest(args.path_bundle), digest(args.restart), digest(args.trace)) != (
        protocol["frozen_path_bundle_sha256"], entry["replay_checkpoint_sha256"], entry["replay_trace_sha256"]
    ):
        raise ValueError("Wrong late replay source")
    config, data, extra, replay, path, inserts, _, shared, old_trace = load_case(
        args, torch, portable_cpu=args.portable_cpu)
    if len(shared["trace"]) != START or len(replay) != END or tuple(i for i in inserts if i > START) != INSERTIONS:
        raise ValueError("Unexpected late insertion schedule")
    headers = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extra["added_frames.csv"])
    raw = frame_prefix(data["training.xyz"], 278) + extra["added.xyz"]
    structures = read(StringIO(raw.decode()), ":", format="extxyz")
    initial = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=initial, device="cpu", default_dtype="float32")
    indices = sorted({i for route in (replay, path) for batch in route[START:] for i in batch})
    graphs = make_graphs(structures, headers, indices, calc)

    args.output.mkdir(parents=True, exist_ok=True)
    prepared = {}
    model_hashes = {}
    reference_trace_difference = None
    for arm in ARMS:
        route = path if arm.startswith("Path-") else replay
        order = deepcopy(route)
        batch_graphs, graph_count = dict(graphs), len(headers)
        if arm.endswith("-Energy"):
            for step in INSERTIONS:
                i = order[step-1][1]
                shadow = deepcopy(batch_graphs[i])
                shadow.forces_weight.zero_()
                batch_graphs[graph_count] = shadow
                order[step-1][1] = graph_count
                graph_count += 1
        prepared[arm] = [order[i-1] for i in INSERTIONS]

        def save(step, model):
            if step in MILESTONES:
                filename = f"step{step}_{arm}.pt"
                output = args.output / filename
                torch.save(model.state_dict(), output)
                model_hashes[filename] = digest(output)

        _, trace, *_ = fit(calc.models[0], batch_graphs, range(graph_count), order, config, args.seed, "cpu",
                            False, resume=deepcopy(shared), after_step=save)
        write(args.output / f"{arm}_trace.csv", trace[START:])
        if arm == "Replay-Full":
            tolerance = dict(atol=1e-6, rtol=1e-4) if args.portable_cpu else {}
            reference_trace_difference = verify_trace(trace, old_trace, **tolerance)
        print(f"{arm}: completed the {END-START} updates", flush=True)
    (args.output / "prepared.json").write_bytes(encoded_json(dict(
        seed=args.seed, anchor=START, end=END, insertion_steps=INSERTIONS, insertion_batches=prepared,
        milestones=MILESTONES, path_bundle_sha256=digest(args.path_bundle), checkpoint_sha256=digest(args.restart),
        protocol_sha256=digest(args.protocol), models_sha256=model_hashes,
        replay_trace_max_abs_difference=reference_trace_difference)))


def score(args):
    _, data, _, _ = trial_package(args.base, args.path_bundle, args.path_smoke)
    panel, geometry, truth = panel_data(args.panel, args.reference)
    prep = json.loads((args.output / "prepared.json").read_bytes())
    if (prep["seed"], prep["protocol_sha256"], prep["milestones"]) != (args.seed, digest(args.protocol), list(MILESTONES)):
        raise ValueError("Scoring setup differs from the prepared run")
    families = defaultdict(list)
    for key, row in panel.items():
        families[row["screened_framework_family"]].append(key)
    if len(panel) != 62 or len(families) != 42:
        raise ValueError("Unexpected evaluation panel")
    names = sorted(families)
    initialize_worker(data["foundation.model"], geometry, args.threads)
    images, paths, by_step = [], [], {}
    for step in MILESTONES:
        models = []
        for arm in ARMS:
            model = args.output / f"step{step}_{arm}.pt"
            if digest(model) != prep["models_sha256"][model.name]:
                raise ValueError("Scoring checkpoint hash differs")
            models.append((arm, model.read_bytes()))
        curves = defaultdict(dict)
        for row in score_seed((args.seed, models)):
            key = row["arm"], row["path_id"]
            if row["image"] in curves[key]:
                raise ValueError("Duplicate predicted image")
            curves[key][row["image"]] = row["energy_eV"]
            images.append(dict(step=step, **row))
        per_arm = {}
        for arm in ARMS:
            errors = {}
            for path in panel:
                curve = curves[arm, path]
                if set(curve) != set(range(7)):
                    raise ValueError("Incomplete predicted band")
                barrier = max(curve.values()) - curve[0]
                errors[path] = 1000 * abs(barrier-truth[path])
                paths.append(dict(step=step, seed=args.seed, arm=arm, path_id=path,
                                  family=panel[path]["screened_framework_family"], barrier_eV=barrier,
                                  reference_eV=truth[path], error_meV=errors[path]))
            per_arm[arm] = np.array([np.mean([errors[p] for p in families[f]]) for f in names])
        path_force = per_arm["Path-Full"] - per_arm["Path-Energy"]
        replay_force = per_arm["Replay-Full"] - per_arm["Replay-Energy"]
        by_step[step] = {"Path force effect": path_force, "Replay force effect": replay_force,
                         "Path-by-force interaction": path_force-replay_force}
    bootstrap = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42
    contrasts, family_rows = [], []

    def append(step, name, change):
        lo, hi = np.quantile(bootstrap @ change, [.025, .975])
        common = dict(seed=args.seed, step=step, contrast=name)
        contrasts.append(dict(common, mean_meV=float(change.mean()), low95_meV=float(lo), high95_meV=float(hi)))
        family_rows.extend(dict(common, family=name, effect_meV=float(value))
                           for name, value in zip(names, change, strict=True))

    for step, effects in by_step.items():
        for name, change in effects.items():
            append(step, name, change)
    trajectory = {step: effects["Path-by-force interaction"] for step, effects in by_step.items()}
    for before, after in zip(MILESTONES[:-1], MILESTONES[1:], strict=True):
        append(after, f"Interaction step {after} minus {before}", trajectory[after]-trajectory[before])
    for name, rows in (("image_predictions", images), ("path_scores", paths), ("contrasts", contrasts),
                       ("family_contrasts", family_rows)):
        write(args.output / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "score"))
    for name in ("protocol", "base", "path_bundle", "path_smoke", "replay_bundle", "replay_smoke", "restart",
                 "trace", "panel", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(29, 43))
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--portable-cpu", action="store_true")
    parser.set_defaults(budget=2)
    args = parser.parse_args()
    {"probe": probe, "score": score}[args.action](args)
