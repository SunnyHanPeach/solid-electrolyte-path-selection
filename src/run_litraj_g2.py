"""Cross the same frozen path frames and Replay batch with two G1 optimizer states."""

import argparse
from collections import defaultdict
from copy import deepcopy
from io import BytesIO, StringIO
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

from ase.io import read
import numpy as np

from run_litraj_g1 import (
    configure_torch, digest, encoded_json, fit, frame_prefix, initialize_worker, load_case,
    make_graphs, panel_data, rows_from_bytes, score_seed, trial_package, verify_trace, write,
)


def update_once(model, graphs, size, replay, config, seed, checkpoint, companion, frame, kind):
    order = [companion, frame]
    if kind == "Energy":
        graphs = dict(graphs)
        graphs[size] = deepcopy(graphs[frame])
        graphs[size].forces_weight.zero_()
        order = [companion, size]
        size += 1
    step = len(checkpoint["trace"])
    updated, trace, *_ = fit(model, graphs, range(size), replay[:step] + [order], config,
                             seed, "cpu", False, resume=deepcopy(checkpoint))
    return updated, float(trace[-1]["gradient_norm"])


def prepare(args, *, cross=None):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from mace.calculators import MACECalculator

    configure_torch(torch, args.threads)
    protocol = json.loads(args.protocol.read_bytes())
    entry = protocol["seeds"][str(args.seed)]
    if (digest(args.path_bundle), digest(args.restart), digest(args.trace)) != (
        protocol["frozen_path_bundle_sha256"], entry["replay_checkpoint_sha256"], entry["replay_trace_sha256"]
    ):
        raise ValueError("G2 training or checkpoint input changed after freezing")
    config, data, extra, replay, path, inserts, region, late, history = load_case(
        args, torch, portable_cpu=args.portable_cpu)
    fixed = entry["g1_late"]
    companion, replay_frame = fixed["companion"], fixed["replay_frame"]
    slot = fixed["source_step"]
    if (replay[slot-1] != [companion, replay_frame] or path[slot-1] != [companion, fixed["path_frame"]]
            or len(late["trace"]) != protocol["anchors"]["late"]):
        raise ValueError("G1 late pair or checkpoint differs")
    images = {row["frame"]: row["index"] for row in protocol["images"]}
    if sorted(images) != list(range(1, 6)) or any(region[i]["path"] != protocol["path_id"] for i in images.values()):
        raise ValueError("Wrong fixed path image roster")
    selected = {fixed["frame"]: fixed["path_frame"]} if args.smoke or cross is not None else images
    anchors = {"late": late}
    early = protocol["anchors"]["early"]

    def capture(network, optimizer, trace, first_energy):
        if len(trace) == early:
            anchors["early"] = dict(model=deepcopy(network.state_dict()), optimizer=deepcopy(optimizer.state_dict()),
                                    trace=list(trace), first_energy=first_energy, rng_cpu=torch.get_rng_state())

    wanted = {companion, replay_frame, *selected.values()}
    if not args.smoke:
        wanted.update(i for batch in replay[:early+1] for i in batch)
    records = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extra["added_frames.csv"])
    raw = frame_prefix(data["training.xyz"], 278) + extra["added.xyz"]
    structures = read(StringIO(raw.decode()), ":", format="extxyz")
    initial = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=initial, device="cpu", default_dtype="float32")
    model = calc.models[0]
    graphs = make_graphs(structures, records, sorted(wanted), calc)
    replay_difference = None
    if not args.smoke:
        _, recreated, *_ = fit(model, graphs, range(len(records)), replay[:early+1], config, args.seed, "cpu",
                                False, save_progress=capture)
        tolerance = dict(atol=1e-6, rtol=1e-4) if args.portable_cpu else {}
        replay_difference = verify_trace(recreated, history, **tolerance)
    args.output.mkdir(parents=True, exist_ok=True)
    if cross is not None:
        return cross(args, model, graphs, len(records), replay, config, anchors, fixed, replay_difference, torch)
    updates = []
    model_index = {}
    for stage, checkpoint in sorted(anchors.items()):
        step = len(checkpoint["trace"])
        arms = [("Replay", replay_frame)] + [(f"Path-{index}", image) for index, image in sorted(selected.items())]
        model_index[stage] = ["Base"]
        torch.save(checkpoint["model"], args.output / f"{stage}_Base.pt")
        for label, frame in arms:
            for kind in ("Full", "Energy"):
                arm = f"{label}-{kind}"
                updated, norm = update_once(model, graphs, len(records), replay, config, args.seed, checkpoint,
                                            companion, frame, kind)
                trained = updated.state_dict()
                torch.save(trained, args.output / f"{stage}_{arm}.pt")
                displacement_sq = sum(float((p.detach().double()-checkpoint["model"][n].double()).square().sum())
                                      for n, p in updated.named_parameters())
                updates.append(dict(seed=args.seed, stage=stage, anchor_step=step, arm=arm, companion=companion,
                                    inserted_frame=frame, preclip_gradient_norm=norm,
                                    clip_coefficient=min(1.0, config["clip_norm"]/(norm+1e-6)),
                                    adam_update_norm=displacement_sq**0.5))
                model_index[stage].append(arm)
        print(f"{stage}: {len(model_index[stage])} frozen models after step {step}", flush=True)
    write(args.output / "updates.csv", updates)
    (args.output / "prepared.json").write_bytes(encoded_json(dict(
        seed=args.seed, model_index=model_index, checkpoint_sha256=entry["replay_checkpoint_sha256"],
        max_abs_replayed_trace_difference=replay_difference, protocol_sha256=digest(args.protocol),
        source_environment=late["identity"]["software"], portable_cpu=args.portable_cpu,
        target_environment={name: version(name) for name in ("torch", "mace-torch", "ase", "numpy", "matscipy")},
        target_platform=platform.platform(), threads=args.threads)))


def evaluate(args):
    _, data, _, _ = trial_package(args.base, args.path_bundle, args.path_smoke)
    panel, geometry, reference = panel_data(args.panel, args.reference)
    protocol = json.loads(args.protocol.read_bytes())
    if args.smoke:
        path = geometry[0][0]
        panel = {path: panel[path]}
        geometry = [g for g in geometry if g[0] == path]
    prepared = json.loads((args.output / "prepared.json").read_bytes())
    if prepared["seed"] != args.seed or prepared["protocol_sha256"] != digest(args.protocol):
        raise ValueError("Scoring inputs differ from the frozen G2 run")
    initialize_worker(data["foundation.model"], geometry, args.threads)
    predicted, errors_out = [], []
    family_paths = defaultdict(list)
    for path, row in panel.items():
        family_paths[row["screened_framework_family"]].append(path)
    families = sorted(family_paths)
    n = len(families)
    draws = np.random.default_rng(20261128).multinomial(n, np.full(n, 1/n), size=10000) / n
    effects = {}
    for stage, arms in prepared["model_index"].items():
        snapshots = [(arm, (args.output / f"{stage}_{arm}.pt").read_bytes()) for arm in arms]
        curves = defaultdict(dict)
        for row in score_seed((args.seed, snapshots)):
            series = curves[row["arm"], row["path_id"]]
            if row["image"] in series:
                raise ValueError("Duplicate predicted image")
            series[row["image"]] = row["energy_eV"]
            predicted.append(dict(stage=stage, **row))
        values = {}
        for arm in arms:
            errors = {}
            for path in panel:
                series = curves[arm, path]
                if set(series) != set(range(7)):
                    raise ValueError("Predicted band is incomplete")
                barrier = max(series.values()) - series[0]
                errors[path] = 1000 * abs(barrier-reference[path])
                errors_out.append(dict(stage=stage, seed=args.seed, arm=arm, path_id=path,
                                       family=panel[path]["screened_framework_family"], barrier_eV=barrier,
                                       reference_eV=reference[path], error_meV=errors[path]))
            values[arm] = np.asarray([np.mean([errors[p] for p in family_paths[f]]) for f in families])
        replay = values["Replay-Full"] - values["Replay-Energy"]
        for row in protocol["images"]:
            i = row["frame"]
            if f"Path-{i}-Full" in values:
                effects[stage, i] = values[f"Path-{i}-Full"] - values[f"Path-{i}-Energy"] - replay
    contrasts, family_rows = [], []

    def estimate(effect, stage, frame, values):
        lo, hi = np.quantile(draws @ values, [.025, .975])
        common = dict(seed=args.seed, effect=effect, stage=stage, frame=frame)
        contrasts.append(dict(common, mean_meV=float(values.mean()), low95_meV=float(lo), high95_meV=float(hi)))
        family_rows.extend(dict(common, family=f, delta_meV=float(x)) for f, x in zip(families, values, strict=True))

    for (stage, i), values in sorted(effects.items()):
        estimate("Path-by-force interaction", stage, i, values)
    if not args.smoke:
        for i in range(1, 6):
            estimate("Late minus early for same image", "paired", i, effects["late", i]-effects["early", i])
        for stage in ("early", "late"):
            endpoint = (effects[stage, 1] + effects[stage, 5]) / 2
            for region in ("high", "internal"):
                reference_mean = np.mean([effects[stage, row["frame"]] for row in protocol["images"]
                                          if row["region"] == region], axis=0)
                estimate(f"Endpoints minus {region}", stage, "endpoints", endpoint-reference_mean)
    for name, data in (("image_predictions", predicted), ("path_scores", errors_out),
                       ("contrasts", contrasts), ("family_contrasts", family_rows)):
        write(args.output / f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "score"))
    for item in ("protocol", "base", "path_bundle", "path_smoke", "replay_bundle", "replay_smoke", "restart",
                 "trace", "panel", "reference", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(29, 43))
    parser.set_defaults(budget=2)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--portable-cpu", action="store_true")
    args = parser.parse_args()
    {"probe": prepare, "score": evaluate}[args.action](args)
