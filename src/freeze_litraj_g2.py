"""Freeze G2's fixed images and Replay pairs from the completed G1 archives."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


EDGE = "mp-1277622_2_1_1_-1_0"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(bundle_file, g1):
    with ZipFile(bundle_file) as bundle:
        plan = json.loads(bundle.read("plan.json"))
        members = {name: bundle.read(name) for name in ("added_frames.csv", "orders.json")}
        if any(hashlib.sha256(raw).hexdigest() != plan["sha256"][name] for name, raw in members.items()):
            raise ValueError("Frozen path input differs")
    frames = list(csv.DictReader(io.StringIO(members["added_frames.csv"].decode())))
    images = [dict(frame=int(row["frame"]), index=i, energy_eV=float(row["energy_eV"]))
              for i, row in enumerate(frames, 278) if row["edge_id"] == EDGE]
    images.sort(key=lambda row: row["frame"])
    if [row["frame"] for row in images] != list(range(1, 6)):
        raise ValueError("Incomplete source path")
    high_peak = max(images[1:-1], key=lambda row: row["energy_eV"])["frame"]
    for row in images:
        row["region"] = "endpoint" if row["frame"] in (1, 5) else (
            "high" if row["frame"] == high_peak else "internal")
        row["relative_energy_eV"] = row["energy_eV"] - images[0]["energy_eV"]
    entries = {}
    for seed in (29, 43):
        folder = g1 / "budget2" / f"seed{seed}"
        receipt = json.loads((folder / "probe.json").read_bytes())
        slots = folder / "slots.csv"
        with slots.open(newline="", encoding="utf-8") as stream:
            selected, = [r for r in csv.DictReader(stream) if r["stage"] == "late" and r["primary"] == "True"]
        if (selected["path"], selected["region"], int(selected["anchor_step"])) != (EDGE, "endpoint", 735):
            raise ValueError("The selected G1 late batch is not the fixed case")
        frozen = json.loads(members["orders.json"])[str(seed)]
        payload = {name: int(selected[name]) for name in (
            "source_step", "companion", "path_frame", "replay_frame", "frame")}
        batch = payload["source_step"] - 1
        if frozen["path1"][batch] != [payload["companion"], payload["path_frame"]] or (
            frozen["replay"][batch] != [payload["companion"], payload["replay_frame"]]
        ):
            raise ValueError("The exact G1 pair is missing from the frozen schedule")
        entries[str(seed)] = dict(g1_late=payload, g1_slots_sha256=digest(slots),
                                  replay_checkpoint_sha256=receipt["source_replay_sha256"],
                                  replay_trace_sha256=receipt["archived_training_trace_sha256"])
    return dict(path_id=EDGE, frozen_path_bundle_sha256=digest(bundle_file), anchors={"early": 35, "late": 735},
                images=images, seeds=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "g1", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(freeze(args.bundle, args.g1), indent=2) + "\n", encoding="utf-8")
