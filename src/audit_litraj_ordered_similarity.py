"""Measure order-aware geometric redundancy in the public training pool."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np


RADII = ("2.8", "3.0", "3.2")
METADATA = None
LIBRARY = None


def initialize(records):
    global METADATA, LIBRARY
    METADATA = records
    LIBRARY = {}
    for radius in RADII:
        per_length = {}
        for key in sorted(set(row["images"] for row in records)):
            ids = np.asarray([i for i, row in enumerate(records) if row["images"] == key])
            features = []
            for i in ids:
                images = records[i]["image_geometry"]
                entries = []
                for frame in images:
                    neighborhood = frame["shells"][radius]
                    angles = np.asarray(neighborhood["angle_histogram"], dtype=float)
                    angles /= max(1, angles.sum())
                    count = sum(neighborhood["coordination"].values())
                    entries.append(np.r_[frame["min_contact_A"] / float(radius), count / 12, angles])
                features.append(entries)
            per_length[key] = ids, np.asarray(features)
        LIBRARY[radius] = per_length


def frechet(query, pool):
    """Discrete Fréchet distances for ordered images, with one row per candidate."""
    distances = np.linalg.norm(query[None, :, None] - pool[:, None, :], axis=-1)
    previous = np.full((len(pool), distances.shape[2] + 1), np.inf)
    previous[:, 0] = 0
    for image in range(distances.shape[1]):
        current = np.full_like(previous, np.inf)
        for destination in range(distances.shape[2]):
            current[:, destination + 1] = np.maximum(
                distances[:, image, destination],
                np.minimum(np.minimum(previous[:, destination + 1], previous[:, destination]),
                           current[:, destination]),
            )
        previous = current
    return previous[:, -1]


def near_neighbors(query):
    record = METADATA[query]
    masks = {
        "other_material": np.asarray([row["material_id"] != record["material_id"] for row in METADATA]),
        "shared_host_formula_other_material": np.asarray([
            row["material_id"] != record["material_id"] and row["host_composition"] == record["host_composition"]
            for row in METADATA
        ]),
    }
    output = []
    for radius, per_length in LIBRARY.items():
        ids, frames = per_length[record["images"]]
        reference = frames[np.searchsorted(ids, query)]
        scores = np.empty(len(METADATA))
        for compare_ids, compare in per_length.values():
            scores[compare_ids] = np.minimum(frechet(reference, compare), frechet(reference[::-1], compare))
        for screen, mask in masks.items():
            fellow = np.flatnonzero(mask)
            if len(fellow) == 0:
                continue
            best = fellow[np.argmin(scores[fellow])]
            output.append(dict(
                path_id=record["path_id"], material_id=record["material_id"], radius_A=radius,
                screen=screen, candidate_count=len(fellow), nearest_path=METADATA[best]["path_id"],
                nearest_material=METADATA[best]["material_id"], distance=float(scores[best]),
            ))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    with args.geometry.open(encoding="utf-8") as handle:
        records = sorted((json.loads(line) for line in handle), key=lambda row: row["path_id"])
    if any("failure" in row for row in records) or len(records) != 1220:
        raise ValueError("Expected all 1,220 validated pre-DFT training paths")
    args.output.mkdir(parents=True, exist_ok=True)
    matches = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(records,)) as executor:
        for index, neighbors in enumerate(executor.map(near_neighbors, range(len(records)), chunksize=3), 1):
            matches.extend(neighbors)
            if index % 50 == 0 or index == len(records):
                print(f"Distance profiles {index}/{len(records)}", flush=True)
    with (args.output / "nearest_paths.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=matches[0])
        writer.writeheader()
        writer.writerows(matches)
    summary = []
    for scope in ("other_material", "shared_host_formula_other_material"):
        groups = {radius: {row["path_id"]: row for row in matches
                           if row["screen"] == scope and row["radius_A"] == radius} for radius in RADII}
        baseline = groups["3.0"]
        for radius in RADII:
            compared = groups[radius]
            agreement = sum(baseline[key]["nearest_path"] == compared[key]["nearest_path"] for key in baseline)
            summary.append(dict(screen=scope, radius_A=radius, queried_paths=len(baseline),
                                same_neighbor_as_radius_3=agreement,
                                median_distance=float(np.median([row["distance"] for row in compared.values()]))))
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
