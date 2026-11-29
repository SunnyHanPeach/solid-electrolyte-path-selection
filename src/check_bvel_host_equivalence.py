"""Verify putative cross-library host matches with periodic symmetry comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path

from ase.utils.structure_comparator import SymmetryEquivalenceCheck

from audit_bvel_host_coverage import normalized_host, read_bvel, read_litraj


HOSTS = None
REFERENCE = None


def setup(candidates, references):
    global HOSTS, REFERENCE
    HOSTS = candidates
    REFERENCE = references


def compare(pair):
    cid, ref = pair
    if HOSTS[cid] is None or REFERENCE[ref] is None:
        return dict(candidate=cid, reference=ref, same_host_atom_count=False, strict=False, standard=False,
                    issue="Cell reduction failed")
    left, right = HOSTS[cid], REFERENCE[ref]
    counts_match = len(left) == len(right)
    return dict(
        candidate=cid, reference=ref, same_host_atom_count=counts_match,
        strict=counts_match and bool(SymmetryEquivalenceCheck(
            angle_tol=.5, ltol=.025, stol=.025, vol_tol=.05, scale_volume=True,
        ).compare(left.copy(), right.copy())),
        standard=counts_match and bool(SymmetryEquivalenceCheck(
            scale_volume=True,
        ).compare(left.copy(), right.copy())),
        issue="",
    )


def prepare_host(record, reduce_cell):
    key, header, raw, count = record
    atoms, _ = normalized_host(header, raw, count)
    if not reduce_cell:
        return key, atoms
    from ase import Atoms
    import spglib

    value = spglib.standardize_cell(
        (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
        to_primitive=True, no_idealize=True, symprec=1e-3,
    )
    if value is None:
        return key, None
    cell, scaled, numbers = value
    return key, Atoms(numbers=numbers, scaled_positions=scaled, cell=cell, pbc=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "litraj", "bvel", "neighbors", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--as-archived-cell", action="store_true")
    args = parser.parse_args()
    with args.neighbors.open(newline="", encoding="utf-8") as handle:
        pairs = sorted({(row["candidate_material"], row["nearest_train_material"])
                        for row in csv.DictReader(handle)})
    candidates = {cid for cid, _ in pairs}
    need_references = {ref for _, ref in pairs}
    args.output.mkdir(parents=True, exist_ok=True)
    prepare = partial(prepare_host, reduce_cell=not args.as_archived_cell)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        lhs = dict(executor.map(prepare, read_bvel(args.bvel, candidates), chunksize=4))
        rhs = dict(executor.map(prepare, (row for row in read_litraj(args.index, args.litraj)
                                          if row[0] in need_references), chunksize=4))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(lhs, rhs)) as executor:
        records = []
        for index, result in enumerate(executor.map(compare, pairs, chunksize=4), 1):
            records.append(result)
            if index % 100 == 0 or index == len(pairs):
                print(f"Periodic comparison {index}/{len(pairs)}", flush=True)
    with (args.output / "periodic_equivalence.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    summary = dict(
        cell_basis="as archived" if args.as_archived_cell else "spglib primitive",
        candidate_materials=len(lhs), shortlisted_pairs=len(pairs),
        candidate_primitive_failures=sum(row is None for row in lhs.values()),
        reference_primitive_failures=sum(row is None for row in rhs.values()),
        pairs_same_host_atom_count=sum(row["same_host_atom_count"] for row in records),
        standard_equivalent_pairs=sum(row["standard"] for row in records),
        strict_equivalent_pairs=sum(row["strict"] for row in records),
        strict_equivalent_candidate_materials=len({row["candidate"] for row in records if row["strict"]}),
    )
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
