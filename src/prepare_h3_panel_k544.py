"""Stage the 5x4x4 confirmation from the verified 4x3x4 A and midpoint."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copy2


BRANCHES = {"A": "k_dense_a", "middle": "k_dense_middle"}
OLD_GRID = b"K_POINTS automatic\n4 3 4 0 0 0"
NEW_GRID = b"K_POINTS automatic\n5 4 4 0 0 0"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    case = args.case
    previous = case / "dense_pair_01"
    receipt = previous / "started/completion"
    if "qualification_batch_exit=0" not in receipt.read_text().splitlines():
        raise ValueError("The 4x3x4 queue has no successful completion receipt")
    manifest = json.loads((previous / "input_manifest.json").read_bytes())
    reference = case / "dense_pair_validation/summary.json"
    report = json.loads(reference.read_bytes())
    if manifest["slot"] != "eval-06" or report["numerical_pair_pass"] is not False:
        raise ValueError("Expected the borderline eval-06 grid comparison")
    source_hashes = {}
    inputs = {}
    entries = {}
    for anchor, name in BRANCHES.items():
        record = manifest["branches"][name]
        if record["kmesh"] != [4, 3, 4] or record["cutoffs_Ry"] != [60, 480]:
            raise ValueError(f"Wrong reference mesh or cutoffs in {name}")
        archived = case / "dense_pair_validation" / name
        if any(digest(archived / file) != expected
               for file, expected in report["branches"][anchor]["archive_sha256"].items()):
            raise ValueError(f"The archived calculation changed: {name}")
        raw = (previous / name / "pw.in").read_bytes()
        if (sha256(raw).hexdigest() != record["input_sha256"] or raw != (archived / "pw.in").read_bytes()
                or len(re.findall(re.escape(OLD_GRID) + rb"(?=\n|$)", raw)) != 1):
            raise ValueError(f"The original input changed: {name}")
        raw = raw.replace(OLD_GRID, NEW_GRID, 1)
        source_hashes[name] = record["input_sha256"]
        inputs[name] = raw
        entries[name] = dict(record, kmesh=[5, 4, 4], variant="k544_confirmation",
                             input_sha256=sha256(raw).hexdigest())

    args.output.mkdir()
    pseudo = args.output / "pseudo"
    pseudo.mkdir()
    for row in manifest["pseudopotentials"].values():
        name = row["filename"]
        copied = Path(copy2(previous / "pseudo" / name, pseudo / name))
        if digest(copied) != row["sha256"]:
            raise ValueError(f"The pseudopotential changed: {name}")
    for name, raw in inputs.items():
        folder = args.output / name
        folder.mkdir()
        (folder / "pw.in").write_bytes(raw)
    manifest.update(
        branches=entries, first_run=list(BRANCHES.values()), reference_summary_sha256=digest(reference),
        reference_grid=[4, 3, 4], reference_input_sha256=source_hashes,
    )
    (args.output / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
