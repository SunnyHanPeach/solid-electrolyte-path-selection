"""Screen prescreened BVEL host motifs against the public LiTraj training library."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from ase import Atoms
from ase.neighborlist import neighbor_list
import numpy as np

from audit_litraj_train_inputs import LATTICE, columns


MATERIAL = re.compile(rb"(?:^|\s)material_id=(mp-\d+)(?:\s|$)")
SCALES = (2.0, 2.5, 3.0)
DR = .10


def frame_blocks(stream):
    while line := stream.readline():
        count = int(line)
        header = stream.readline()
        atom_lines = b"".join(stream.readline() for _ in range(count))
        yield header, atom_lines, count


def normalized_host(header, atom_lines, count):
    cols = columns(header)
    records = [line.split() for line in atom_lines.splitlines()]
    if len(records) != count:
        raise ValueError("Incomplete archived structure")
    names = [line[cols["species"]][0].decode() for line in records]
    coordinates = np.asarray([line[cols["pos"]] for line in records], dtype=float)
    cell = np.fromstring(LATTICE.search(header)[1].decode(), sep=" ").reshape(3, 3)
    mask = np.asarray([name != "Li" for name in names])
    if not np.any(mask):
        raise ValueError("No non-Li host atoms")
    host = Counter(name for name, keep in zip(names, mask) if keep)
    divisor = math.gcd(*host.values())
    groups = sorted(n // divisor for n in host.values())
    length = (abs(float(np.linalg.det(cell))) / int(np.count_nonzero(mask))) ** (1 / 3)
    atoms = Atoms(numbers=np.ones(len(coordinates[mask]), dtype=int), positions=coordinates[mask]/length,
                  cell=cell/length, pbc=True)
    return atoms, groups


def digest_host(record):
    key, header, raw, count = record
    atoms, groups = normalized_host(header, raw, count)
    centers, distances = neighbor_list("id", atoms, cutoff=max(SCALES), self_interaction=False)
    if np.any(distances < 1e-7):
        return dict(material_id=key, failure="Coincident atom pair in the periodic host")
    bins = np.floor(distances / DR).astype(int)
    descriptors = {}
    for radius in SCALES:
        width = int(round(radius / DR))
        mask = distances < radius
        histogram = np.zeros((len(atoms), width))
        np.add.at(histogram, (centers[mask], bins[mask]), 1)
        if not np.any(histogram):
            return dict(material_id=key, failure="No host neighbours in normalized radial range")
        vec = np.r_[np.log1p(histogram.mean(axis=0)), np.log1p(histogram.std(axis=0))]
        descriptors[str(radius)] = (vec / np.linalg.norm(vec)).tolist()
    return dict(material_id=key, anonymous_host_ratio=groups, host_atoms=len(atoms),
                geometry_sha256=sha256(header + raw).hexdigest(), descriptors=descriptors)


def read_litraj(index, archive):
    representative = {}
    with index.open(encoding="utf-8-sig", newline="") as handle:
        for row in sorted(csv.DictReader(handle), key=lambda item: item["edge_id"]):
            if row["_split"] == "train":
                representative.setdefault(row["material_id"], row["edge_id"])
    with ZipFile(archive) as zipped:
        for material, path in sorted(representative.items()):
            with zipped.open(f"nebDFT2k/{path}_init.xyz") as trajectory:
                yield (material, *next(frame_blocks(trajectory)))


def read_bvel(archive, wanted):
    used = set()
    with ZipFile(archive) as zipped:
        for split in ("train", "val", "test"):
            with zipped.open(f"BVEL13k/BVEL13k_{split}.xyz") as trajectory:
                for header, lines, count in frame_blocks(trajectory):
                    match = MATERIAL.search(header)
                    if match:
                        material = match[1].decode()
                        if material in wanted and material not in used:
                            used.add(material)
                            yield material, header, lines, count
    if used != wanted:
        raise ValueError(f"Missing {len(wanted - used)} requested public candidate structures")


def nearest(records, references):
    by_ratio = defaultdict(list)
    for record in references:
        if "failure" not in record:
            by_ratio[tuple(record["anonymous_host_ratio"])].append(record)
    matches = []
    for record in records:
        if "failure" in record:
            continue
        family = by_ratio[tuple(record["anonymous_host_ratio"])]
        for radius in SCALES:
            key = str(radius)
            if not family:
                continue
            vector = np.asarray(record["descriptors"][key])
            distance = np.linalg.norm(np.asarray([row["descriptors"][key] for row in family]) - vector, axis=1)
            idx = int(np.argmin(distance))
            matches.append(dict(candidate_material=record["material_id"], radius_in_host_units=radius,
                                candidates=len(family), nearest_train_material=family[idx]["material_id"],
                                distance=float(distance[idx])))
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "litraj", "bvel", "prescreen", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    with ZipFile(args.prescreen) as archive:
        with archive.open("per_path.csv") as raw:
            from io import TextIOWrapper
            wanted = {row["material_id"] for row in csv.DictReader(TextIOWrapper(raw, encoding="utf-8"))}
    if len(wanted) != 2534:
        raise ValueError(f"Expected 2,534 audited candidate materials, got {len(wanted)}")
    args.output.mkdir(parents=True, exist_ok=True)
    data = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for name, collection in (
            ("train", read_litraj(args.index, args.litraj)),
            ("candidate", read_bvel(args.bvel, wanted)),
        ):
            results = []
            with (args.output / f"{name}_host_fingerprints.jsonl").open("x", encoding="utf-8") as out:
                for index, result in enumerate(executor.map(digest_host, collection, chunksize=4), 1):
                    results.append(result)
                    out.write(json.dumps(result, allow_nan=False) + "\n")
                    if index % 100 == 0:
                        print(f"{name}: {index} host geometries", flush=True)
            data[name] = results
    matches = nearest(data["candidate"], data["train"])
    with (args.output / "candidate_host_neighbors.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=matches[0])
        writer.writeheader()
        writer.writerows(matches)
    ref = {row["candidate_material"]: row for row in matches if row["radius_in_host_units"] == 2.5}
    summary = dict(
        train_reference_materials=len(data["train"]), candidate_materials=len(data["candidate"]),
        candidate_materials_with_matching_anonymous_ratio=len(ref), distance_sensitivity=[],
    )
    for radius in SCALES:
        group = [row for row in matches if row["radius_in_host_units"] == radius]
        same = sum(row["nearest_train_material"] == ref[row["candidate_material"]]["nearest_train_material"]
                   for row in group)
        summary["distance_sensitivity"].append(dict(
            radius=radius, same_nearest_as_2_5=same, median_distance=float(np.median([r["distance"] for r in group]))
        ))
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
