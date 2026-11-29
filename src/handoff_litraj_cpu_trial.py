"""Verify a common Windows-to-Linux CPU handoff of model, Adam state and RNG."""

import argparse
from io import BytesIO, StringIO
import json
import math
from pathlib import Path

from ase.io import read

from audit_phase_b0 import frame_prefix
from audit_phase_h2_evaluation import digest
from freeze_litraj_offline_trial import encoded_json, rows_from_bytes
from run_ef import fit, make_graphs
from run_litraj_offline_trial import configure_torch, training_identity, trial_package


ARMS = ("path3", "path4", "replay")
PORTABLE = ("arm", "seed", "device", "dtype", "steps", "trial_sha256", "base_sha256",
            "schedule_sha256", "deterministic", "tf32", "trainer_sha256")


def inspect(snapshot, identity, torch):
    source = snapshot["identity"]
    if any(source[key] != identity[key] for key in PORTABLE):
        raise ValueError(f"Protected trial fields differ for {identity['arm']}")
    if (source["software"]["torch"].split("+")[0] != identity["software"]["torch"].split("+")[0]
            or any(source["software"][key] != identity["software"][key]
                   for key in ("mace-torch", "ase", "matscipy"))):
        raise ValueError("Incompatible MACE, ASE, Torch or neighbor library")
    trace = snapshot["trace"]
    step = len(trace)
    if (not 0 < step < 760 or step % 35 or [row["step"] for row in trace] != list(range(1, step + 1))
            or not all(math.isfinite(row[k]) for row in trace for k in ("loss", "gradient_norm"))):
        raise ValueError("Invalid protected training trace")
    adam = snapshot["optimizer"]["state"]
    if not adam or max(float(slot["step"]) for slot in adam.values()) != step:
        raise ValueError("Incomplete Adam optimizer state")
    tensors = [*snapshot["model"].values(), *(slot[k] for slot in adam.values() for k in ("exp_avg", "exp_avg_sq"))]
    if not all(torch.isfinite(tensor).all().item() for tensor in tensors):
        raise ValueError("Nonfinite model parameters or Adam moments")
    if snapshot["rng_cpu"].dtype != torch.uint8 or not snapshot["rng_cpu"].numel():
        raise ValueError("Missing CPU RNG state")
    return step


def main():
    import torch
    from mace.calculators import MACECalculator

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "bundle", "receipt", "source_checkpoints", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--start-root", type=Path)
    args = parser.parse_args()
    if (args.comparison is None) != (args.start_root is None):
        raise ValueError("Preparing a restart requires an independent source probe")
    args.device, args.seed = "cpu", 17
    configure_torch(torch, args.threads)
    plan, data, lock, extras = trial_package(args.base, args.bundle, args.receipt)
    jobs = json.loads(extras["orders.json"])["17"]
    frames = rows_from_bytes(data["training_frames.csv"])[:278] + rows_from_bytes(extras["added_frames.csv"])
    images = read(StringIO((frame_prefix(data["training.xyz"], 278) + extras["added.xyz"]).decode()),
                  ":", format="extxyz")
    foundation = torch.load(BytesIO(data["foundation.model"]), map_location="cpu", weights_only=False)
    calc = MACECalculator(models=foundation, device="cpu", default_dtype="float32")
    records = []
    for arm in ARMS:
        args.arm = arm
        order = jobs[arm]
        path = args.source_checkpoints / f"{arm}.pt"
        identity = training_identity(args, lock, order, torch)
        with path.open("rb") as handle:
            snapshot = torch.load(handle, map_location="cpu", weights_only=True)
        step = inspect(snapshot, identity, torch)
        graphs = make_graphs(images, frames, sorted(set(order[step])), calc)
        _, trace, _, _, _, _ = fit(calc.models[0], graphs, range(len(frames)), order[:step + 1],
                                   plan["training"], 17, "cpu", False, resume=snapshot)
        records.append(dict(arm=arm, snapshot_sha256=digest(path), step=step, next_update=trace[-1],
                            source_identity=snapshot["identity"], target_identity=identity))
    if len({row["step"] for row in records}) != 1:
        raise ValueError("Arms lack a common migration step")

    if args.comparison is not None:
        local = {row["arm"]: row for row in json.loads(args.comparison.read_bytes())["arms"]}
        for row in records:
            before = local[row["arm"]]
            if (before["snapshot_sha256"], before["step"], before["target_identity"]) != (
                    row["snapshot_sha256"], row["step"], row["source_identity"]):
                raise ValueError("Source probe used a different checkpoint or runtime")
            row["source_next_update"] = before["next_update"]
            for key in ("loss", "gradient_norm"):
                if not math.isclose(row["next_update"][key], before["next_update"][key], rel_tol=1e-4, abs_tol=1e-6):
                    raise ValueError(f"Resume probe differs for {row['arm']}: {key}")
        args.start_root.mkdir(parents=True)
        for row in records:
            arm = row["arm"]
            folder = args.start_root / "seed17" / arm
            folder.mkdir(parents=True)
            snapshot = torch.load(args.source_checkpoints / f"{arm}.pt", map_location="cpu", weights_only=True)
            snapshot["identity"] = row["target_identity"]
            torch.save(snapshot, folder / "restart.pt")
    receipt = dict(common_step=records[0]["step"], arms=records,
                   source_target_probe_passed=args.comparison is not None,
                   tolerance=dict(relative=1e-4, absolute=1e-6))
    with args.output.open("xb") as stream:
        stream.write(encoded_json(receipt))
    print(encoded_json(receipt).decode(), flush=True)


if __name__ == "__main__":
    main()
