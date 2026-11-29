"""Verify public training-band labels and prepare an equal-exposure selection pool."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from ase import Atoms
from ase.geometry import find_mic
from ase.io import read, write as write_ase
import numpy as np
from pymatgen.core import Structure

from audit_litraj_train_inputs import parse_geometry
from audit_phase_h2_evaluation import D0_BUNDLE_SHA256, digest, fit_pair, framework, rows
from audit_public_neb_reuse import FP_HASH, checked
from audit_signed_barriers import REFERENCE_SHA256
from phase_h1_shortlist import anonymous_formula, write


def inspect(row, source, repo):
    sys.path.insert(0, str(repo / "experiment2"))
    from prepare_data import labeled_frame, metadata, raw_frames

    key = row["path_id"]
    with ZipFile(source) as archive:
        init = archive.read(f"nebDFT2k/{key}_init.xyz")
        member = f"nebDFT2k/{key}_relaxed.xyz"
        if sha256(init).hexdigest() != row["input_sha256"]:
            raise ValueError(f"Initial trajectory does not match frozen catalogue: {key}")
        geometry = list(parse_geometry(init))
        first_cell, species, _, _ = geometry[0]
        try:
            if len(geometry) != int(row["images"]) or len(species) != int(row["atoms"]):
                raise ValueError("Geometry count differs from the catalogue")
            seen = 0
            for _, _, _, header, body in raw_frames(archive, member):
                fields = metadata(header)
                labeled_frame(fields, body)
                props = fields[b"Properties"].split(b":")
                if props[:6] != [b"species", b"S", b"1", b"pos", b"R", b"3"]:
                    raise ValueError("Unexpected atomic coordinate columns")
                if tuple(line.split()[0].decode() for line in body) != species:
                    raise ValueError("Relaxed atom order differs")
                xyz = np.array([line.split()[1:4] for line in body], dtype=float)
                cell = np.fromstring(fields[b"Lattice"].decode(), sep=" ").reshape(3, 3)
                if (not np.isfinite(xyz).all() or not np.allclose(cell, first_cell, rtol=0, atol=1e-6)
                        or fields[b"pbc"].split() != [b"T", b"T", b"T"]):
                    raise ValueError("Invalid or non-fixed relaxed geometry")
                seen += 1
            if seen != len(geometry):
                raise ValueError("Incomplete relaxed path")
            return dict(path_id=key, material_id=row["material_id"], atoms=len(species),
                        images=seen, complete=True, issue="")
        except (KeyError, ValueError) as error:
            return dict(path_id=key, material_id=row["material_id"], atoms=len(species),
                        images=len(geometry), complete=False, issue=str(error))


def host(atoms):
    return framework(Structure(atoms.cell.array, atoms.get_chemical_symbols(),
                               atoms.positions, coords_are_cartesian=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "archive", "base", "reference", "fp_reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = args.repo / "results"
    source = result / "phase_h3_public_cost_expansion/litraj_train_geometry_catalogue.csv"
    catalog = sorted(rows(source), key=lambda row: row["path_id"])
    if digest(args.archive) != REFERENCE_SHA256 or digest(args.base) != D0_BUNDLE_SHA256:
        raise ValueError("Frozen public archive or D0 bundle changed")
    with ZipFile(args.archive) as archive:
        train = {r["edge_id"] for r in csv.DictReader(archive.read("nebDFT2k/nebDFT2k_index.csv").decode().splitlines())
                 if r["_split"] == "train"}
    if len(train) != 1220 or {r["path_id"] for r in catalog} != train:
        raise ValueError("The catalogue must cover the official train split only")

    args.output.mkdir(parents=True)
    operation = partial(inspect, source=args.archive, repo=args.repo)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        inventory = list(pool.map(operation, catalog, chunksize=12))
    write(args.output / "label_inventory.csv", inventory)
    print(f"Valid complete labels on {sum(row['complete'] for row in inventory)}/{len(inventory)} bands", flush=True)

    with ZipFile(args.base) as bundle:
        training = list(csv.DictReader(bundle.read("training_frames.csv").decode().splitlines()))[:278]
        internal_eval = list(csv.DictReader(bundle.read("evaluation_frames.csv").decode().splitlines()))
        d0 = read(StringIO(bundle.read("training.xyz").decode()), index="0:278", format="extxyz")
    known = {row["material_id"] for row in training + internal_eval}
    known.update(row["edge_id"].split("_", 1)[0] for row in rows(result / "phase_b3_a/path_utility_labels.csv"))
    sizes = Counter(int(row["n_atoms"]) for row in training)
    groups = defaultdict(set)
    for row in inventory:
        if row["images"] == 5 and sizes[row["atoms"]] >= 2 and row["material_id"] not in known:
            groups[row["atoms"]].add(row["material_id"])
    atoms = min(groups, key=lambda count: (-len(groups[count]), count))

    refs = defaultdict(list)
    for i, image in enumerate(d0):
        structure = host(image)
        refs[anonymous_formula(structure)].append(("D0", f"D0-{i:03}", structure))
    fp = json.loads(gzip.decompress(checked(args.fp_reference, FP_HASH)))["pathways"]
    for row in rows(result / "public_neb_panel/panel_paths.csv"):
        key = row["path_id"]
        if row["use_for_external_scoring"] == "True":
            structure = framework(Structure.from_dict(fp[key]["full_fp_neb_input"]["source_start_endpoint_structure"]))
            refs[anonymous_formula(structure)].append(("FP-DeErr", key, structure))

    pool_rows = []
    possible = [r for r in catalog if int(r["atoms"]) == atoms and int(r["images"]) == 5
                and r["material_id"] not in known]
    tasks = []
    frames = {}
    with ZipFile(args.archive) as archive:
        for row in possible:
            key = row["path_id"]
            path = read(StringIO(archive.read(f"nebDFT2k/{key}_init.xyz").decode()), ":", format="extxyz")
            frames[key] = path
            structure = host(path[0])
            tasks.extend((kind, key, ref_id, structure, ref) for kind, ref_id, ref in refs[anonymous_formula(structure)])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        hits = [r for r in pool.map(fit_pair, tasks, chunksize=4) if r["anonymous_framework_fit"]]
    blocked = {r["public_id"] for r in hits}
    full = {r["path_id"] for r in inventory if r["complete"]}
    images = []
    for row in possible:
        key = row["path_id"]
        included = key in full and key not in blocked and float(row["min_contact_A"]) >= 1.2
        pool_rows.append({**row, "has_complete_labels": key in full, "blocked_framework": key in blocked,
                          "included": included})
        if included:
            mover = int(row["moving_li_index"])
            path = frames[key]
            points = np.array([image.positions[mover] for image in path])
            _, length = find_mic(np.diff(points, axis=0), path[0].cell, True)
            if np.any(length <= 0):
                raise ValueError(f"Repeated coordinate on initial band: {key}")
            coordinate = np.r_[0., np.cumsum(length)] / sum(length)
            coordinate[-1] = 1.
            for i, original in enumerate(path):
                image = Atoms(numbers=original.numbers, positions=original.positions, cell=original.cell, pbc=True)
                image.info.update(cohort="candidate", edge_id=key, image=i + 1, moving=mover, s=coordinate[i])
                images.append(image)
    write(args.output / "pool.csv", pool_rows)
    write(args.output / "framework_hits.csv", hits, ("cohort", "public_id", "reference_key",
                                                     "same_framework_elements", "exact_framework_fit", "anonymous_framework_fit"))
    b5 = json.loads((result / "phase_b5_r/manifest.json").read_bytes())
    reference = checked(args.reference, b5["geometry_sha256"]["reference_images.xyz"])
    (args.output / "reference_images.xyz").write_bytes(reference)
    write_ase(args.output / "candidate_images.xyz", images, format="extxyz")
    (args.output / "historical_images.xyz").touch(exist_ok=False)
    from ase.data import chemical_symbols

    ref_frames = read(args.reference, ":", format="extxyz")
    species = sorted({chemical_symbols[int(z)] for image in images + ref_frames for z in image.numbers})
    report = dict(
        atoms=atoms, images_per_path=5, possible=len(possible),
        candidates=sum(r["included"] for r in pool_rows), catalogue_paths=len(inventory),
        complete_labeled_paths=len(full), complete_labeled_images=sum(row["images"] for row in inventory if row["complete"]),
        other_strata_distinct_materials={str(k): len(v) for k, v in sorted(groups.items())},
        checked_geometry_pairs=dict(Counter(task[0] for task in tasks)),
        framework_blocked_paths=len(blocked), species=species, archive_sha256=REFERENCE_SHA256,
        catalogue_sha256=digest(source), d0_bundle_sha256=D0_BUNDLE_SHA256,
        candidate_geometry_sha256=digest(args.output / "candidate_images.xyz"), sealed_labels_read=0,
    )
    (args.output / "pool_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
