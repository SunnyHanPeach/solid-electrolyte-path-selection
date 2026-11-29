"""Recover label-complete archived VASP NEB geometries with log provenance."""

import argparse
import bz2
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from ase.io import iread, read, write
import numpy as np


class DigestingTextLines:
    def __init__(self, handle, name):
        self.handle = handle
        self.name = name
        self.digest = sha256()

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if not line:
            raise StopIteration
        return line

    def readline(self):
        line = self.handle.readline()
        self.digest.update(line)
        return line.decode("ascii", errors="replace")


def recover(log, source):
    with ExitStack() as entered:
        member = log["member"]
        if source.is_file():
            archive = entered.enter_context(ZipFile(source))
            raw = entered.enter_context(archive.open(member))
        else:
            raw = entered.enter_context((source / member).open("rb"))
        if member.endswith(".bz2"):
            raw = entered.enter_context(bz2.BZ2File(raw, mode="rb"))
        elif member.endswith(".gz"):
            raw = entered.enter_context(gzip.GzipFile(fileobj=raw, mode="rb"))
        handle = DigestingTextLines(raw, member)
        frame = None
        for frame in iread(handle, index=":", format="vasp-out", parallel=False):
            pass
        for _ in handle:
            pass
        if handle.digest.hexdigest() != log["log_sha256"] or frame is None:
            raise ValueError(f"Archived geometry could not be verified: {member}")
    actual_energy = frame.get_potential_energy()
    forces = frame.get_forces()
    if (len(frame) != int(log["atoms"]) or
            abs(actual_energy - float(log["energy_sigma0_eV"])) > 1e-6 or
            forces.shape != (len(frame), 3) or not np.isfinite(forces).all()):
        raise ValueError(f"Recovered energy, forces or atom count differ: {member}")
    frame.info.update(source_log_sha256=log["log_sha256"], source_member=member,
                      image_index=int(log["image_or_stage"]))
    return frame


def recover_band(task, source, output, allow_variable_cell):
    path_id, rows = task
    record = dict(path_id=path_id, images=len(rows))
    try:
        images = [recover(log, source) for log in rows]
        reference = images[0]
        if any(not np.array_equal(frame.numbers, reference.numbers) for frame in images[1:]):
            raise ValueError("Element order differs between images")
        cell_delta = float(max(np.max(np.abs(frame.cell.array-reference.cell.array)) for frame in images))
        fixed_cell = cell_delta <= 1e-5
        if not fixed_cell and not allow_variable_cell:
            raise ValueError("Cell differs between images")
        target = output / (sha256(path_id.encode()).hexdigest()[:16] + ".extxyz")
        for frame in images:
            frame.info.update(path_id=path_id, archived_fixed_cell=fixed_cell)
        staged = target.with_suffix(".partial")
        write(staged, images, format="extxyz")
        restored = read(staged, index=":", format="extxyz")
        if len(restored) != len(images) or any(
            not np.allclose(a.get_forces(), b.get_forces(), rtol=0, atol=1e-7)
            or abs(a.get_potential_energy()-b.get_potential_energy()) > 1e-7
            for a, b in zip(images, restored)
        ):
            raise ValueError("Exported labels fail round-trip verification")
        staged.replace(target)
        return {**record, "outcome": "verified", "output": target.name, "fixed_cell": fixed_cell,
                "largest_cell_component_change_A": cell_delta,
                "sha256": sha256(target.read_bytes()).hexdigest()}
    except (AttributeError, IndexError, KeyError, RuntimeError, StopIteration, ValueError, OSError) as error:
        return {**record, "outcome": "flagged", "error": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-variable-cell", action="store_true")
    args = parser.parse_args()
    with (args.ledger / "path_timing.csv").open(encoding="utf-8", newline="") as handle:
        eligible = {row["band_id"]: int(row["expected_internal_images"]) + 2
                    for row in csv.DictReader(handle)
                    if row["band_group_verified"] == "True"
                    and row["all_interior_report_relaxation_stop"] == "True"}
    logs = defaultdict(list)
    with (args.ledger / "outcar_timings.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["band_id"] in eligible and row["image_or_stage"].isdigit()
                    and row["archive_variant"] == "primary"):
                logs[row["band_id"]].append(row)
    tasks = []
    for key, count in sorted(eligible.items()):
        group = sorted(logs[key], key=lambda row: int(row["image_or_stage"]))
        if [int(row["image_or_stage"]) for row in group] == list(range(count)):
            tasks.append((key, group))
    args.output.mkdir(parents=True, exist_ok=True)
    operation = partial(recover_band, source=args.source, output=args.output,
                        allow_variable_cell=args.allow_variable_cell)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        result = []
        for index, record in enumerate(executor.map(operation, tasks), 1):
            result.append(record)
            if index % 5 == 0 or index == len(tasks):
                print(f"Recovered and checked {index}/{len(tasks)} bands", flush=True)
    with (args.output / "labels_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"{sum(item['outcome'] == 'verified' for item in result)}/{len(tasks)} passed", flush=True)


if __name__ == "__main__":
    main()
