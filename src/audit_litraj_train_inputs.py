"""Extract DFT-before geometry and costing covariates for LiTraj training paths."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np


LATTICE = re.compile(rb'Lattice="([^"]+)"')
PROPERTIES = re.compile(rb"Properties=([^\s]+)")
PBC = re.compile(rb'pbc="([^"]+)"')
RADII = (2.5, 2.8, 3.0, 3.2, 3.5)


def columns(header):
    names = PROPERTIES.search(header)[1].decode().split(":")
    offsets = {}
    start = 0
    for index in range(0, len(names), 3):
        width = int(names[index + 2])
        offsets[names[index]] = slice(start, start + width)
        start += width
    return offsets


def parse_geometry(raw):
    lines = raw.splitlines()
    cursor = 0
    while cursor < len(lines):
        n = int(lines[cursor])
        header = lines[cursor + 1]
        cursor += 2
        cell = np.fromstring(LATTICE.search(header)[1].decode(), sep=" ").reshape(3, 3)
        if PBC.search(header)[1].split() != [b"T", b"T", b"T"]:
            raise ValueError("Expected a fully periodic LiTraj cell")
        column = columns(header)
        line = [row.split() for row in lines[cursor:cursor + n]]
        kinds = tuple(row[column["species"]][0].decode() for row in line)
        coordinates = np.asarray([row[column["pos"]] for row in line], dtype=float)
        unfrozen = [i for i, row in enumerate(line) if row[column["freezed"]][0] == b"F"]
        if len(unfrozen) != 1 or kinds[unfrozen[0]] != "Li":
            raise ValueError(f"Unexpected moving atom mask: {unfrozen}")
        yield cell, kinds, coordinates, unfrozen[0]
        cursor += n


def minimum_images(delta, cell):
    """Find all shortest images needed for a skew periodic lattice."""
    fractional = delta @ np.linalg.inv(cell)
    fractional -= np.rint(fractional)
    central = fractional @ cell
    upper = np.max(np.linalg.norm(central, axis=-1))
    smallest_singular = np.linalg.svd(cell, compute_uv=False)[-1]
    # An image outside this interval cannot improve the central image bound.
    width = math.ceil(upper / smallest_singular + 0.5)
    if width > 8:
        raise ValueError("Periodic search requires a lattice-reduced rerun")
    shifts = np.asarray(list(product(range(-width, width + 1), repeat=3)))
    closest = central.copy()
    best_squared = np.sum(central**2, axis=-1)
    for vectors in np.array_split(shifts, max(1, math.ceil(len(shifts) / 32))):
        trial = (fractional[..., None, :] + vectors) @ cell
        squared = np.sum(trial**2, axis=-1)
        chosen = np.argmin(squared, axis=-1)
        distance = np.take_along_axis(squared, chosen[..., None], axis=-1)[..., 0]
        displacement = np.take_along_axis(trial, chosen[..., None, None], axis=-2)[..., 0, :]
        update = distance < best_squared
        best_squared[update] = distance[update]
        closest[update] = displacement[update]
    return closest, np.sqrt(best_squared)


def fingerprint(cell, positions, kinds, moving):
    mask = np.arange(len(positions)) != moving
    vectors, distances = minimum_images(positions[mask] - positions[moving], cell)
    species = np.asarray(kinds)[mask]
    if np.any(distances <= 1e-8):
        raise ValueError("An image has coincident sites")
    direction = vectors / distances[:, None]
    pairs = np.triu_indices(len(distances), 1)
    theta_cosines = np.sum(direction[pairs[0]] * direction[pairs[1]], axis=1)
    stats = {}
    for radius in RADII:
        shell = distances <= radius
        angles = theta_cosines[shell[pairs[0]] & shell[pairs[1]]]
        coord = Counter(species[shell])
        counts = np.histogram(angles, bins=np.linspace(-1.0, 1.00000001, 13))[0]
        stats[str(radius)] = {"coordination": dict(sorted(coord.items())),
                              "angle_histogram": counts.tolist()}
    return dict(min_contact_A=float(np.min(distances)), shells=stats)


def evaluate(row, archive):
    material, path = row["material_id"], row["edge_id"]
    with ZipFile(archive) as zipped:
        raw = zipped.read(f"nebDFT2k/{path}_init.xyz")
    identity = dict(material_id=material, path_id=path, chemsys=row["chemsys"],
                    input_sha256=sha256(raw).hexdigest(), bvse_eV=float(row["em_bvse"]))
    try:
        frames = list(parse_geometry(raw))
        cell, kinds, start, moving = frames[0]
        if any(tuple(symbols) != kinds or index != moving or not np.allclose(box, cell, rtol=0, atol=1e-8)
               for box, symbols, _, index in frames[1:]):
            raise ValueError("Image order, migration identity or lattice changed")
        points = np.asarray([positions[moving] for _, _, positions, _ in frames])
        _, lengths = minimum_images(np.diff(points, axis=0), cell)
        reciprocal = 2 * np.pi * np.linalg.inv(cell).T
        host = Counter(element for element in kinds if element != "Li")
        divisor = math.gcd(*host.values())
        host_key = "|".join(f"{symbol}:{host[symbol] // divisor}" for symbol in sorted(host))
        images = [fingerprint(cell, xyz, kinds, moving) for _, _, xyz, _ in frames]
        return {
            **identity, "host_composition": host_key, "atoms": len(start), "moving_li_index": moving,
            "images": len(frames), "cell_volume_A3": float(abs(np.linalg.det(cell))),
            "kgrid_proxy": {str(spacing): np.ceil(np.linalg.norm(reciprocal, axis=1) / spacing)
                            .astype(int).tolist() for spacing in (0.25, 0.30, 0.35)},
            "hop_arc_A": float(sum(lengths)), "min_contact_A": min(image["min_contact_A"] for image in images),
            "image_geometry": images,
        }
    except (IndexError, KeyError, ValueError, np.linalg.LinAlgError) as error:
        return {**identity, "failure": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with args.index.open(encoding="utf-8-sig", newline="") as handle:
        paths = [row for row in csv.DictReader(handle) if row["_split"] == "train"]
    if len(paths) != 1220 or len({row["edge_id"] for row in paths}) != len(paths):
        raise ValueError("Unexpected LiTraj training cohort")
    processed, failed = 0, 0
    with (args.output.open("x", encoding="utf-8") as handle,
          ProcessPoolExecutor(max_workers=args.workers) as executor):
        for row in executor.map(partial(evaluate, archive=args.archive), paths, chunksize=2):
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            processed += 1
            failed += "failure" in row
            if processed % 50 == 0 or processed == len(paths):
                handle.flush()
                print(f"LiTraj train geometry {processed}/{len(paths)}, flagged {failed}", flush=True)


if __name__ == "__main__":
    main()
