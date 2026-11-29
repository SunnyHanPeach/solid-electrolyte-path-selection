"""Independently verify the public initial trajectory distances under PBC."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from ase.geometry import find_mic
import numpy as np

from audit_litraj_train_inputs import minimum_images, parse_geometry


def verify(record, archive):
    path = record["path_id"]
    with ZipFile(archive) as zipped:
        raw = zipped.read(f"nebDFT2k/{path}_init.xyz")
    if sha256(raw).hexdigest() != record["input_sha256"]:
        raise ValueError(f"Input geometry changed: {path}")
    images = list(parse_geometry(raw))
    seed = int(record["input_sha256"][:16], 16)
    rng = np.random.default_rng(seed)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation[:, -1] *= np.linalg.det(rotation)
    basis_change = np.eye(3)
    basis_change[1, 0] = 1 if seed % 2 == 0 else -1
    translation = rng.uniform(-1, 1, size=3)
    distances_error = invariance_error = 0.0
    initial_contacts = []
    coordinates = []
    for cell, _, positions, mover in images:
        mask = np.arange(len(positions)) != mover
        original = positions[mask]-positions[mover]
        _, direct = minimum_images(original, cell)
        _, independent = find_mic(original, cell, pbc=True)
        distances_error = max(distances_error, float(np.max(abs(direct-independent))))
        new_cell = basis_change @ cell @ rotation
        shifted = (positions @ rotation + translation) @ np.linalg.inv(new_cell)
        shifted = (shifted - np.floor(shifted)) @ new_cell
        order = rng.permutation(len(shifted))
        new_mover = int(np.flatnonzero(order == mover)[0])
        new_mask = np.arange(len(shifted)) != new_mover
        altered = shifted[order]
        _, transformed = find_mic(altered[new_mask]-altered[new_mover], new_cell, pbc=True)
        invariance_error = max(invariance_error, float(np.max(abs(np.sort(direct)-np.sort(transformed)))))
        initial_contacts.append(float(min(independent)))
        coordinates.append(positions[mover])
    _, segments = find_mic(np.diff(coordinates, axis=0), images[0][0], pbc=True)
    return dict(
        path_id=path, image_count=len(images),
        independent_distance_max_difference_A=distances_error,
        transformed_distance_max_difference_A=invariance_error,
        minimum_contact_difference_A=abs(record["min_contact_A"]-min(initial_contacts)),
        reaction_arc_difference_A=abs(record["hop_arc_A"]-float(sum(segments))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    with args.geometry.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    args.output.mkdir(parents=True, exist_ok=True)
    result = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, row in enumerate(executor.map(partial(verify, archive=args.archive), records,
                                                 chunksize=3), 1):
            result.append(row)
            if index % 100 == 0 or index == len(records):
                print(f"Independent periodic checks {index}/{len(records)}", flush=True)
    with (args.output / "periodic_checks.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    limits = {key: max(row[key] for row in result) for key in result[0] if key.endswith("_A")}
    pass_count = sum(all(row[key] <= 1e-6 for key in limits) for row in result)
    summary = dict(paths=len(result), checked_images=sum(row["image_count"] for row in result),
                   tolerance_A=1e-6, passed_paths=pass_count, maximum_differences=limits)
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
