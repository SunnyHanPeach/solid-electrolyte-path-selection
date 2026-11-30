"""Cross model weights and Adam history while keeping the G2 insertion fixed."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from run_litraj_g2 import prepare, update_once
from run_litraj_g1 import digest, encoded_json, initialize_worker, panel_data, score_seed, trial_package, write


STAGES = ("early", "late")
ARMS = ("Path-Full", "Path-Energy", "Replay-Full", "Replay-Energy")


def same_parameters(current, archived, torch):
    old = torch.load(archived, map_location="cpu", weights_only=True)
    return current.keys() == old.keys() and all(torch.equal(value, old[k]) for k, value in current.items())


def probe(args, model, graphs, graph_count, replay, config, states, fixed, step_difference, torch):
    archive = args.previous / f"seed{args.seed}"
    bundles, updates = {}, []
    saved_cpu_rng = states["early"]["rng_cpu"]
    if states["early"]["optimizer"]["param_groups"] != states["late"]["optimizer"]["param_groups"]:
        raise ValueError("Different Adam hyperparameters or parameter order")
    for model_stage in STAGES:
        if not same_parameters(states[model_stage]["model"], archive / f"{model_stage}_Base.pt", torch):
            raise ValueError("G2 reference model parameters did not reconstruct exactly")
        for adam_stage in STAGES:
            cell = f"{model_stage}_model_{adam_stage}_adam"
            state = dict(states[model_stage], optimizer=states[adam_stage]["optimizer"], rng_cpu=saved_cpu_rng)
            keep = {}
            all_match = model_stage == adam_stage
            for arm in ARMS:
                dataset, kind = arm.split("-")
                image = fixed["path_frame" if dataset == "Path" else "replay_frame"]
                updated, gradient = update_once(model, graphs, graph_count, replay, config, args.seed, state,
                                                fixed["companion"], image, kind)
                keep[arm] = updated.state_dict()
                if model_stage == adam_stage:
                    old_arm = f"Path-{fixed['frame']}-{kind}" if dataset == "Path" else arm
                    all_match &= same_parameters(keep[arm], archive / f"{model_stage}_{old_arm}.pt", torch)
                theta = states[model_stage]["model"]
                dtheta = sum(float((p.detach().double()-theta[name].double()).square().sum())
                             for name, p in updated.named_parameters())**0.5
                updates.append(dict(seed=args.seed, cell=cell, arm=arm, source_frame=image,
                                    preclip_gradient_norm=gradient, adam_update_norm=dtheta,
                                    clip_coefficient=min(1.0, config["clip_norm"]/(gradient+1e-6))))
            if not all_match:
                for arm, state_dict in keep.items():
                    torch.save(state_dict, args.output / f"{cell}_{arm}.pt")
            bundles[cell] = dict(model_stage=model_stage, adam_stage=adam_stage, reused_g2=all_match)
            print(f"{cell}: {'verified G2 identity' if all_match else 'four states ready to score'}", flush=True)
    write(args.output / "updates.csv", updates)
    (args.output / "prepared.json").write_bytes(encoded_json(dict(
        seed=args.seed, frame=fixed["frame"], companion=fixed["companion"], replay_frame=fixed["replay_frame"],
        adam_steps={k: len(v["trace"]) for k, v in states.items()}, cells=bundles,
        early_replay_trace_max_abs_difference=step_difference,
        g2_scores_sha256=digest(archive / "path_scores.csv"), g2_protocol_sha256=digest(args.protocol))))


def evaluate(args):
    _, data, _, _ = trial_package(args.base, args.path_bundle, args.path_smoke)
    panel, geometries, truth = panel_data(args.panel, args.reference)
    prepared = json.loads((args.output / "prepared.json").read_bytes())
    archive = args.previous / f"seed{args.seed}" / "path_scores.csv"
    if (prepared["seed"], prepared["g2_protocol_sha256"], prepared["g2_scores_sha256"]) != (
            args.seed, digest(args.protocol), digest(archive)):
        raise ValueError("G3 preparation, protocol or G2 scores changed")
    with archive.open(newline="", encoding="utf-8-sig") as stream:
        previous = {(r["stage"], r["arm"], r["path_id"]): r for r in csv.DictReader(stream)}
    initialize_worker(data["foundation.model"], geometries, args.threads)
    families = defaultdict(list)
    for key, row in panel.items():
        families[row["screened_framework_family"]].append(key)
    if len(panel) != 62 or len(families) != 42:
        raise ValueError("G3 requires the complete G2 panel")
    names = sorted(families)
    images, paths, value = [], [], {}
    for cell, spec in prepared["cells"].items():
        curves = defaultdict(dict)
        if not spec["reused_g2"]:
            models = [(arm, (args.output / f"{cell}_{arm}.pt").read_bytes()) for arm in ARMS]
            for row in score_seed((args.seed, models)):
                curve = curves[row["arm"], row["path_id"]]
                if row["image"] in curve:
                    raise ValueError("Duplicate image score")
                curve[row["image"]] = row["energy_eV"]
                images.append(dict(cell=cell, **row))
        errors = {}
        for arm in ARMS:
            per_path = {}
            for key, row in panel.items():
                if spec["reused_g2"]:
                    old_arm = arm.replace("Path-", f"Path-{prepared['frame']}-", 1)
                    old = previous[spec["model_stage"], old_arm, key]
                    barrier = float(old["barrier_eV"])
                    if int(old["seed"]) != args.seed or old["family"] != row["screened_framework_family"] or (
                        float(old["reference_eV"]) != truth[key]
                    ):
                        raise ValueError("G2 scoring identities differ")
                else:
                    curve = curves[arm, key]
                    if set(curve) != set(range(7)):
                        raise ValueError("Incomplete image predictions")
                    barrier = max(curve.values()) - curve[0]
                err = 1000 * abs(barrier-truth[key])
                per_path[key] = err
                paths.append(dict(seed=args.seed, cell=cell, arm=arm, path_id=key, family=row["screened_framework_family"],
                                  barrier_eV=barrier, reference_eV=truth[key], error_meV=err,
                                  reused_g2=spec["reused_g2"]))
            errors[arm] = np.array([np.mean([per_path[p] for p in families[f]]) for f in names])
        value[spec["model_stage"], spec["adam_stage"]] = (
            errors["Path-Full"]-errors["Path-Energy"]-errors["Replay-Full"]+errors["Replay-Energy"])
    ee, el, le, ll = (value[m, a] for m in STAGES for a in STAGES)
    effects = {f"{m} model / {a} Adam": value[m, a] for m in STAGES for a in STAGES}
    effects.update({
        "model main effect": ((le-ee) + (ll-el))/2,
        "Adam main effect": ((el-ee) + (ll-le))/2,
        "model by Adam interaction": ll-le-el+ee,
        "model effect with early Adam": le-ee, "model effect with late Adam": ll-el,
        "Adam effect with early model": el-ee, "Adam effect with late model": ll-le,
        "matched late minus matched early": ll-ee,
    })
    counts = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42
    contrasts, paired = [], []
    for label, vector in effects.items():
        lo, hi = np.quantile(counts @ vector, [.025, .975])
        common = dict(seed=args.seed, contrast=label)
        contrasts.append(dict(common, mean_meV=float(vector.mean()), low95_meV=float(lo), high95_meV=float(hi)))
        paired.extend(dict(common, family=f, effect_meV=float(delta)) for f, delta in zip(names, vector, strict=True))
    for name, results in (("image_predictions", images), ("path_scores", paths), ("contrasts", contrasts),
                          ("family_contrasts", paired)):
        write(args.output / f"{name}.csv", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("probe", "score"))
    for name in ("protocol", "base", "path_bundle", "path_smoke", "replay_bundle", "replay_smoke", "restart",
                 "trace", "panel", "reference", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--previous", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=(29, 43))
    cli.add_argument("--threads", default=4, type=int)
    cli.add_argument("--portable-cpu", action="store_true")
    cli.set_defaults(budget=2, smoke=False)
    args = cli.parse_args()
    if args.action == "probe":
        prepare(args, cross=probe)
    else:
        evaluate(args)
