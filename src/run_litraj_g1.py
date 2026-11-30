"""Run matched, one-step FP-DeErr probes from common archived Replay histories."""

import argparse
from collections import defaultdict
from copy import deepcopy
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ase.io import read

from audit_phase_b0 import frame_prefix
from audit_phase_h2_evaluation import digest, rows
from freeze_litraj_offline_trial import encoded_json, rows_from_bytes
from phase_h1_shortlist import write
from run_ef import build_batch, fit, make_graphs
from run_litraj_offline_trial import configure_torch, panel_data, training_identity, trial_package
from score_public_neb_pair import initialize_worker, score_seed


ARMS = ("Base", "Path-Full", "Path-Energy", "Replay-Full", "Replay-Energy")
PATH_IDS = {1: ("mp-27417_0_1_0_0_0",),
            2: ("mp-1277622_2_1_1_-1_0", "mp-1285020_0_2_0_1_0")}


def load_case(args, torch, *, portable_cpu=False):
    plan, data, lock, extra = trial_package(args.base, args.path_bundle, args.path_smoke)
    _, _, replay_lock, replay_extra = trial_package(args.base, args.replay_bundle, args.replay_smoke)
    frozen = json.loads(extra["orders.json"])[str(args.seed)]
    replay_orders = json.loads(replay_extra["orders.json"])[str(args.seed)]
    if (lock["path_budget"], replay_lock["path_budget"]) != (args.budget, args.budget):
        raise ValueError("Wrong path budget")
    if any(frozen[item] != replay_orders[item] for item in ("pure", "replay")):
        raise ValueError("Path and Replay histories differ outside the treatment")
    selection = next(x for x in lock["assignments"] if x["method"] == ("BVSE" if args.budget == 1 else "BVSE+SOAP"))
    if tuple(sorted(selection["path_ids"].split("|"))) != PATH_IDS[args.budget]:
        raise ValueError("The G1 path differs from H4")
    replay, path = frozen["replay"], frozen[selection["arm"]]
    sizes = [int(row["n_atoms"]) for row in rows_from_bytes(data["training_frames.csv"])[:278]]
    added = rows_from_bytes(extra["added_frames.csv"])
    sizes.extend(int(row["n_atoms"]) for row in added)
    inserts = {}
    for i, (p, r) in enumerate(zip(path, replay, strict=True), 1):
        if p == r:
            continue
        if len(p) != 2 or len(r) != 2 or p[0] != r[0] or p[1] < 278 or max(r) >= 278:
            raise ValueError(f"Invalid pairing at insertion {i}")
        if [sizes[j] for j in p] != [sizes[j] for j in r]:
            raise ValueError(f"Unequal atom dose at insertion {i}")
        inserts[i] = p[1]
    if len(inserts) != 25 * args.budget:
        raise ValueError("Wrong number of real insertions")
    region, by_edge = {}, defaultdict(list)
    for i in sorted(set(inserts.values())):
        row = added[i-278]
        by_edge[row["edge_id"]].append((int(row["frame"]), i, float(row["energy_eV"])))
    for edge, frames in by_edge.items():
        frames.sort()
        if [k for k, _, _ in frames] != list(range(1, 6)):
            raise ValueError(f"Incomplete ordered path: {edge}")
        high = max(frames[1:-1], key=lambda entry: entry[2])[1]
        endpoint = {frames[0][1], frames[-1][1]}
        for frame, i, energy in frames:
            region[i] = dict(path=edge, frame=frame, relative_energy_eV=energy-frames[0][2],
                             region="endpoint" if i in endpoint else "high" if i == high else "internal")
    old = torch.load(args.restart, map_location="cpu", weights_only=True)
    identity = training_identity(SimpleNamespace(seed=args.seed, threads=args.threads, arm="replay",
                              bundle=args.replay_bundle, device="cpu"), replay_lock, replay, torch)
    if set(old) != {"identity", "model", "optimizer", "trace", "first_energy", "rng_cpu"}:
        raise ValueError("Archived Replay checkpoint does not match current training configuration")
    if portable_cpu:
        from handoff_litraj_cpu_trial import inspect

        inspect(old, identity, torch)
    elif old["identity"] != identity:
        raise ValueError("Archived Replay checkpoint does not match current training configuration")
    trace = rows(args.trace)
    if digest(args.trace) != json.loads(args.trace.with_name("done.json").read_bytes())["trace_sha256"]:
        raise ValueError("Archived Replay training log changed")
    verify_trace(old["trace"], trace)
    return plan["training"], data, extra, replay, path, inserts, region, old, trace


def verify_trace(fresh, saved, *, atol=1e-7, rtol=1e-7):
    if len(fresh) > len(saved):
        raise ValueError("Historical trace is shorter than the reconstructed trace")
    largest = 0.0
    for actual, expected in zip(fresh, saved):
        if int(actual["step"]) != int(expected["step"]):
            raise ValueError("Step identity differs from the archived history")
        a, b = ([float(row[key]) for key in ("loss", "gradient_norm")] for row in (actual, expected))
        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)
        largest = max(largest, max(abs(x-y) for x, y in zip(a, b, strict=True)))
    return largest


def parameter_groups(names):
    groups = {"network": list(range(len(names)))}
    for i, name in enumerate(names):
        prefix = name.partition(".")[0]
        block = {"node_embedding": "embedding", "interactions": "interaction",
                 "products": "interaction", "readouts": "readout", "scale_shift": "readout"}.get(prefix, "other")
        groups.setdefault(block, []).append(i)
    return groups


def vectors(model, batch, config, mixed, torch):
    from mace.modules.loss import mean_squared_error_forces, weighted_mean_squared_error_energy

    pred = model(batch.to_dict(), training=True, compute_force=True)
    energy = config["energy_weight"] * weighted_mean_squared_error_energy(batch, pred)
    forces = config["forces_weight"] * mean_squared_error_forces(batch, pred)
    losses = {"energy": energy, "full": energy + forces}
    if mixed:
        if batch.forces_weight.numel() != 2:
            raise ValueError("Expected a matched two-graph batch")
        weights = batch.forces_weight.clone()
        batch.forces_weight = weights * weights.new_tensor([1, 0])
        companion = config["forces_weight"] * mean_squared_error_forces(batch, pred)
        batch.forces_weight = weights * weights.new_tensor([0, 1])
        added = config["forces_weight"] * mean_squared_error_forces(batch, pred)
        torch.testing.assert_close(companion + added, forces)
        losses.update(energy_arm=energy + companion, companion_force=companion, added_force=added)
    else:
        losses["d0_force"] = forces
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    result = {}
    for i, (name, loss) in enumerate(losses.items(), 1):
        grads = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=i < len(losses))
        result[name] = tuple(torch.zeros_like(p).view(-1) if g is None else g.detach().reshape(-1)
                             for p, g in zip(parameters, grads, strict=True))
    return result


def norm_cosine(left, right, indices, torch):
    a = torch.cat([left[i] for i in indices]).double()
    b = torch.cat([right[i] for i in indices]).double()
    na, nb = float(a.norm()), float(b.norm())
    return na, nb, float(a.dot(b) / (na*nb)) if na and nb else None


def run_probes(args):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from mace.calculators import MACECalculator

    configure_torch(torch, args.threads)
    config, data, extra, replay, path, inserts, region, late, trace = load_case(args, torch)
    model = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=model, device="cpu", default_dtype="float32")
    model = calc.models[0].requires_grad_(True)
    headers = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extra["added_frames.csv"])
    payload = frame_prefix(data["training.xyz"], 278) + extra["added.xyz"]
    images = read(StringIO(payload.decode()), ":", format="extxyz")
    indices = sorted({i for batch in path + replay for i in batch})
    graphs = make_graphs(images, headers, indices, calc)
    args.output.mkdir(parents=True, exist_ok=True)
    source = {}
    anchors = {"early": 35} if args.smoke else {"early": 35, "middle": 350, "late": len(late["trace"])}
    if list(anchors.values()) != sorted(set(anchors.values())):
        raise ValueError("Unexpected late Replay checkpoint index")

    def capture(network, optimizer, history, first_energy):
        if len(history) in anchors.values():
            source[len(history)] = dict(model=deepcopy(network.state_dict()), optimizer=deepcopy(optimizer.state_dict()),
                                       trace=list(history), first_energy=first_energy, rng_cpu=torch.get_rng_state())

    print(f"Reconstructing archived Replay history to step {max(k for k in anchors.values() if k <= 350)}", flush=True)
    end = max(k for k in anchors.values() if k <= 350) + 1
    _, reconstructed, _, _, _, _ = fit(model, graphs, range(len(headers)), replay[:end], config,
                                        args.seed, "cpu", False, save_progress=capture)
    trace_max = verify_trace(reconstructed, trace)
    if not args.smoke:
        source[len(late["trace"])] = late
    names = [name for name, value in model.named_parameters() if value.requires_grad]
    layers = parameter_groups(names)
    names_by_group = {k: [names[i] for i in ix] for k, ix in layers.items()}
    measured, updates, slots = [], [], []
    for stage, step in anchors.items():
        shared = source[step]
        candidate = min(i for i in inserts if i > step)
        d0_step = min(i for i in range(step+1, len(replay)+1) if i not in inserts)
        cases = {candidate}
        if not args.smoke:
            for path_id in PATH_IDS[args.budget]:
                for kind in ("endpoint", "internal", "high"):
                    cases.add(min((i for i, frame in inserts.items() if region[frame]["path"] == path_id
                                   and region[frame]["region"] == kind), key=lambda i: (abs(i-candidate), i)))
        shared_model = deepcopy(model).train().requires_grad_(True)
        shared_model.load_state_dict(shared["model"], strict=True)
        torch.set_rng_state(shared["rng_cpu"])
        group0 = vectors(shared_model, build_batch(graphs, replay[d0_step-1], "cpu"), config, False, torch)
        common = dict(stage=stage, anchor_step=step)
        torch.save(shared["model"], args.output / f"{stage}_Base.pt")
        for slot in sorted(cases):
            path_batch, replay_batch = path[slot-1], replay[slot-1]
            trial = dict(common, source_step=slot, primary=slot == candidate, d0_source_step=d0_step,
                         companion=path_batch[0], path_frame=path_batch[1], replay_frame=replay_batch[1],
                         **region[path_batch[1]])
            slots.append(trial)
            torch.set_rng_state(shared["rng_cpu"])
            pg = vectors(shared_model, build_batch(graphs, path_batch, "cpu"), config, True, torch)
            torch.set_rng_state(shared["rng_cpu"])
            rg = vectors(shared_model, build_batch(graphs, replay_batch, "cpu"), config, True, torch)
            for label, left, right in (
                ("Path force / Replay force", pg["added_force"], rg["added_force"]),
                ("Path force / D0 total", pg["added_force"], group0["full"]),
                ("Replay force / D0 total", rg["added_force"], group0["full"]),
                ("Path force / D0 force", pg["added_force"], group0["d0_force"]),
                ("Replay force / D0 force", rg["added_force"], group0["d0_force"]),
                ("Path force / companion force", pg["added_force"], pg["companion_force"]),
                ("Replay force / companion force", rg["added_force"], rg["companion_force"]),
                ("Path force / batch energy", pg["added_force"], pg["energy"]),
                ("Replay force / batch energy", rg["added_force"], rg["energy"]),
            ):
                for layer, ix in layers.items():
                    norm_a, norm_b, cosine = norm_cosine(left, right, ix, torch)
                    measured.append(dict(trial, contrast=label, layer=layer, norm_left=norm_a, norm_right=norm_b,
                                         cosine=cosine))
            if slot != candidate:
                continue
            displacements = {}
            base_parameters = dict(shared_model.named_parameters())
            for label, batch, grad in (("Path", path_batch, pg), ("Replay", replay_batch, rg)):
                for arm, g_name in (("Full", "full"), ("Energy", "energy_arm")):
                    g, batch_ids = graphs, batch
                    index_limit = len(headers)
                    if arm == "Energy":
                        changed = deepcopy(graphs[batch[1]])
                        changed.forces_weight.zero_()
                        g = dict(graphs)
                        g[index_limit] = changed
                        batch_ids = [batch[0], index_limit]
                        index_limit += 1
                    model_after, arm_trace, _, _, _, _ = fit(model, g, range(index_limit),
                         replay[:step] + [batch_ids], config, args.seed, "cpu", False, resume=deepcopy(shared))
                    preclip = float(arm_trace[-1]["gradient_norm"])
                    tested = float(torch.cat(grad[g_name]).norm())
                    # Independent FP32 second derivatives can vary with autograd reduction order.
                    np.testing.assert_allclose(preclip, tested, rtol=2e-4, atol=1e-6)
                    delta = tuple((p-base_parameters[n]).detach().reshape(-1) for n, p in model_after.named_parameters()
                                  if n in names)
                    full_name = f"{label}-{arm}"
                    displacements[full_name] = delta
                    for layer, ix in layers.items():
                        dn, gn, angle = norm_cosine(delta, tuple(-v for v in grad[g_name]), ix, torch)
                        updates.append(dict(trial, arm=full_name, layer=layer, norm_actual_update=dn,
                                            norm_preclip_gradient=gn, cosine_update_vs_negative_gradient=angle,
                                            global_clip_coefficient=min(1.0, config["clip_norm"]/(preclip+1e-6)),
                                            fit_global_preclip_norm=preclip,
                                            independent_norm_relative_error=abs(tested-preclip)/preclip))
                    torch.save(model_after.state_dict(), args.output / f"{stage}_{full_name}.pt")
            for label in ("Path", "Replay"):
                full, energy = (displacements[f"{label}-{kind}"] for kind in ("Full", "Energy"))
                for layer, ix in layers.items():
                    dn, gn, angle = norm_cosine(full, energy, ix, torch)
                    updates.append(dict(trial, arm=f"{label} Full vs Energy", layer=layer, norm_actual_update=dn,
                                        norm_preclip_gradient="", cosine_update_vs_negative_gradient="",
                                        global_clip_coefficient="", norm_energy_update=gn, cosine_full_vs_energy=angle))
        print(f"{stage}: common step {step}, primary insertion {candidate}, {len(cases)} batches checked", flush=True)
    for row in updates:
        row.setdefault("norm_energy_update", "")
        row.setdefault("cosine_full_vs_energy", "")
        row.setdefault("fit_global_preclip_norm", "")
        row.setdefault("independent_norm_relative_error", "")
    write(args.output / "gradients.csv", measured)
    write(args.output / "updates.csv", updates)
    write(args.output / "slots.csv", slots)
    (args.output / "probe.json").write_bytes(encoded_json(dict(
        seed=args.seed, budget=args.budget, smoke=args.smoke, anchors=anchors,
        source_replay_sha256=digest(args.restart), archived_training_trace_sha256=digest(args.trace),
        prefix_rows_recreated=len(reconstructed), max_abs_replay_trace_difference=trace_max,
        parameter_groups=names_by_group)))


def score_probes(args):
    _, data, _, _ = trial_package(args.base, args.path_bundle, args.path_smoke)
    panel, geometries, reference = panel_data(args.panel, args.reference)
    probes = json.loads((args.output / "probe.json").read_bytes())
    if args.smoke:
        key = geometries[0][0]
        panel = {key: panel[key]}
        geometries = [g for g in geometries if g[0] == key]
    initialize_worker(data["foundation.model"], geometries, args.threads)
    points, path_rows, contrasts = [], [], []
    for stage, step in probes["anchors"].items():
        models = [(arm, (args.output / f"{stage}_{arm}.pt").read_bytes()) for arm in ARMS]
        pred = score_seed((args.seed, models))
        curves = defaultdict(dict)
        for row in pred:
            curves[row["arm"], row["path_id"]][row["image"]] = float(row["energy_eV"])
            points.append(dict(stage=stage, anchor_step=step, **row))
        errors = {arm: {} for arm in ARMS}
        for arm in ARMS:
            for key, meta in panel.items():
                series = curves[arm, key]
                if set(series) != set(range(7)):
                    raise ValueError("Incomplete predicted energy profile")
                barrier = max(series.values()) - series[0]
                errors[arm][key] = 1000 * abs(barrier-reference[key])
                path_rows.append(dict(stage=stage, anchor_step=step, seed=args.seed, budget=args.budget,
                     arm=arm, path_id=key, family=meta["screened_framework_family"], barrier_eV=barrier,
                     reference_eV=reference[key], abs_error_meV=errors[arm][key]))
        groups = defaultdict(list)
        for key, meta in panel.items():
            groups[meta["screened_framework_family"]].append(key)
        arms = {arm: np.array([np.mean([err[k] for k in groups[f]]) for f in sorted(groups)])
                for arm, err in errors.items()}
        differences = {f"{arm} vs Base": arms[arm]-arms["Base"] for arm in ARMS[1:]}
        differences.update({
            "Path force effect": arms["Path-Full"]-arms["Path-Energy"],
            "Replay force effect": arms["Replay-Full"]-arms["Replay-Energy"],
            "Path-by-force interaction": (arms["Path-Full"]-arms["Path-Energy"]) -
                                         (arms["Replay-Full"]-arms["Replay-Energy"]),
        })
        n = len(groups)
        counts = np.random.default_rng(20261128).multinomial(n, np.full(n, 1/n), size=10000)
        for label, delta in differences.items():
            lo, hi = np.quantile(counts @ delta / n, [.025, .975])
            contrasts.append(dict(stage=stage, anchor_step=step, seed=args.seed, budget=args.budget,
                                  contrast=label, mean_meV=float(delta.mean()), low95_meV=float(lo),
                                  high95_meV=float(hi), n_families=n))
    for name, records in (("image_predictions", points), ("path_scores", path_rows), ("contrasts", contrasts)):
        write(args.output / f"{name}.csv", records)
    (args.output / "scored.json").write_bytes(encoded_json(dict(
        models=len(ARMS)*len(probes["anchors"]), paths=len(panel), families=len(groups),
        output_sha256={name: digest(args.output / f"{name}.csv") for name in (
            "gradients", "updates", "slots", "image_predictions", "path_scores", "contrasts")})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "score"))
    for item in ("base", "path_bundle", "path_smoke", "replay_bundle", "replay_smoke", "restart",
                 "trace", "panel", "reference", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(29, 43))
    parser.add_argument("--budget", required=True, type=int, choices=(1, 2))
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    {"probe": run_probes, "score": score_probes}[args.action](args)
