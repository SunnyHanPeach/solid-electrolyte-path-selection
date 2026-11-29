"""Recover lithium NEB timing and band labels from versioned public VASP archives."""

import argparse
import bz2
import csv
from datetime import datetime
import gzip
from hashlib import new as new_hash, sha1, sha256
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile


SOURCES = {
    "saimat": {
        "url": "https://github.com/sai-mat-group/migration-barriers-project-public",
        "hash_type": "sha256",
        "digest": "a3ca5f60576f67dc65de5aaf563eb8c37b088e3425d1b4e820c7b5eac285fc52",
    },
    "titanate": {
        "url": "https://archive.materialscloud.org/records/1etna-5se79",
        "hash_type": "md5",
        "digest": "674e7fa7c3b2c5d718e20ececd511719",
    },
}
SAIMAT_COMMIT = "f74e882287c64e93f6a6bb74c3645d87728d68a0"

FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
OUTCAR = re.compile(r"OUTCAR(?:\.back)?(?:\.(?:bz2|gz))?$")


def archive_members(path):
    """Read only relevant members. Never unpack arbitrary files into the workspace."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            return {PurePosixPath(name): archive.read(name) for name in archive.namelist()
                    if wanted(PurePosixPath(name).name)}
    with tarfile.open(path, "r:*") as archive:
        return {PurePosixPath(member.name): archive.extractfile(member).read() for member in archive
                if member.isfile() and wanted(PurePosixPath(member.name).name)}


def wanted(name):
    return name in {"INCAR", "neb.dat", "audit.csv"} or OUTCAR.fullmatch(name)


def last(text, pattern, convert=str):
    matches = re.findall(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
    return convert(matches[-1]) if matches else None


def vasp_parameters(raw):
    text = raw.decode(errors="replace")
    return dict((key.upper(), value.strip()) for key, value in
                re.findall(r"(?:^|;)\s*([\w]+)\s*=\s*([^\n;!#]+)", text, re.M))


def parse_log(source, band, path, payload):
    if path.suffix == ".bz2":
        payload = bz2.decompress(payload)
    elif path.suffix == ".gz":
        payload = gzip.decompress(payload)
    text = payload.decode(errors="replace")
    version = last(text[:4000], r"^\s*(vasp\.[\w.]+)")
    started = last(text[:4000], r"\bdate\s+(\d{4}\.\d{2}\.\d{2}\s+\d{2}:\d{2}:\d{2})")
    elapsed = last(text, rf"Elapsed time \(sec\):\s*({FLOAT})", float)
    image = path.parent.name
    return dict(
        source=source, band_id=band.as_posix(), member=path.as_posix(),
        log_sha256=sha256(payload).hexdigest(), image_or_stage=image,
        archive_variant="backup" if ".back" in path.name else "primary",
        vasp_version=version, start_timestamp=started, elapsed_seconds=elapsed,
        total_cores=last(text[:8000], r"^\s*running on\s+(\d+)\s+(?:total\s+)?cores\b", int),
        cores_per_image=last(text[:8000], r"each image running on\s+(\d+)\s+cores\b", int),
        atoms=last(text[:800000], r"\bNIONS\s*=\s*(\d+)", int),
        kpoints=last(text[:800000], r"\bNKPTS\s*=\s*(\d+)", int),
        energy_sigma0_eV=last(text, rf"energy\(sigma->0\)\s*=\s*({FLOAT})", float),
        electronic_loops=len(re.findall(r"^\s*LOOP:", text, re.M)),
        ionic_loops=len(re.findall(r"^\s*LOOP\+:", text, re.M)),
        relaxation_stop_reported="reached required accuracy" in text,
    )


def audit_reference(band, members, current):
    """Check the re-parsed energies and timings against the companion local table."""
    reference = members.get(band / "audit.csv")
    if reference is None or not current:
        return None
    table = list(csv.DictReader(reference.decode("utf-8-sig").splitlines()))
    records = {int(row["image_or_stage"]): row for row in current}
    for row in table:
        image = records[int(row["image"])]
        for column, field, tolerance in (
            ("sigma0_energy_eV", "energy_sigma0_eV", 1e-7),
            ("elapsed_s", "elapsed_seconds", 0.001),
            ("CI_image_cores", "cores_per_image", 0),
        ):
            if row.get(column) and (image[field] is None
                                    or abs(image[field] - float(row[column])) > tolerance):
                raise ValueError(f"Companion audit mismatch: {band}, image {row['image']}, {field}")
    return len(table)


def band_timing(interior, expected):
    """Use the longest concurrent image as a job-walltime estimate."""
    if len(interior) != expected or not interior or any(
        not all(row[key] for key in ("start_timestamp", "elapsed_seconds", "total_cores",
                                     "cores_per_image")) for row in interior
    ):
        return None, None
    starts = [datetime.strptime(" ".join(row["start_timestamp"].split()), "%Y.%m.%d %H:%M:%S")
              for row in interior]
    totals = {row["total_cores"] for row in interior}
    per_image = {row["cores_per_image"] for row in interior}
    if ((max(starts) - min(starts)).total_seconds() > 2 or len(totals) != 1
            or len(per_image) != 1 or next(iter(totals)) != expected * next(iter(per_image))):
        return None, None
    return max(row["elapsed_seconds"] for row in interior), next(iter(totals))


def summarize_band(source, band, members, logs):
    params = vasp_parameters(members.get(band / "INCAR", b""))
    composite = band.name == "stitched_hops"
    primary = [row for row in logs if row["archive_variant"] == "primary"]
    images = sorted((row for row in primary if row["image_or_stage"].isdigit()),
                    key=lambda row: int(row["image_or_stage"]))
    expected = int(params["IMAGES"]) if "IMAGES" in params else None
    images_complete = expected is not None and [
        int(row["image_or_stage"]) for row in images
    ] == list(range(expected + 2))
    # A stitched presentation or an incomplete image set does not identify a job.
    interior = [row for row in images if expected and 1 <= int(row["image_or_stage"]) <= expected]
    wall, cores = (None, None) if composite else band_timing(interior, expected)
    endpoints = sorted((row for row in primary if row["image_or_stage"] in {"initial", "final"}),
                       key=lambda row: row["image_or_stage"] != "initial")
    endpoint_basis = "separate_initial_final_logs"
    if not endpoints:
        endpoints = [row for row in images if expected and int(row["image_or_stage"]) in {0, expected + 1}]
        endpoint_basis = "separate_numeric_endpoint_logs"
    if (len(endpoints) != 2 or any(not row["elapsed_seconds"] or not row["total_cores"]
                                   or row["cores_per_image"] for row in endpoints)
            or len({row["log_sha256"] for row in endpoints}) != 2):
        endpoints, endpoint_basis = [], None
    endpoint_costs = [row["total_cores"] * row["elapsed_seconds"] / 3600 for row in endpoints]
    endpoint_cost = sum(endpoint_costs)
    band_cost = wall * cores / 3600 if wall is not None else None
    energies = [row["energy_sigma0_eV"] for row in images]
    has_profile = images_complete and all(energy is not None for energy in energies)
    reference_profile = members.get(band / "neb.dat")
    profile_diff = None
    if has_profile and reference_profile is not None:
        reported = [float(line.split()[2]) for line in reference_profile.decode().splitlines()
                    if line.strip()]
        if len(reported) == len(energies):
            profile_diff = max(abs(energy - energies[0] - reference)
                               for energy, reference in zip(energies, reported))
    reference_rows = audit_reference(band, members, images)
    return dict(
        source=source, band_id=band.as_posix(), source_url=SOURCES[source]["url"],
        band_kind=("stitched_profile" if composite else
                   "CI-NEB" if params.get("LCLIMB", "").strip(".").upper() in {"T", "TRUE"} else
                   "NEB" if expected else "unresolved"),
        incar_gga=params.get("GGA"), incar_metagga=params.get("METAGGA"),
        incar_nelect=params.get("NELECT"), incar_encut_eV=params.get("ENCUT"),
        incar_ediffg=params.get("EDIFFG"),
        expected_internal_images=expected, archived_internal_logs=len(interior),
        endpoint_cost_basis=endpoint_basis, archived_endpoint_jobs=len(endpoints),
        endpoint_a_log_sha256=endpoints[0]["log_sha256"] if endpoints else None,
        endpoint_b_log_sha256=endpoints[1]["log_sha256"] if endpoints else None,
        endpoint_a_declared_core_hours=endpoint_costs[0] if endpoints else None,
        endpoint_b_declared_core_hours=endpoint_costs[1] if endpoints else None,
        vasp_band_total_cores=cores, max_recorded_image_elapsed_s=wall,
        estimated_band_core_hours=band_cost,
        endpoint_declared_core_hours=endpoint_cost if endpoints else None,
        observed_stages_estimated_core_hours=(
            band_cost + endpoint_cost if band_cost is not None else None
        ),
        band_group_verified=wall is not None,
        all_interior_report_relaxation_stop=bool(interior) and all(
            row["relaxation_stop_reported"] for row in interior
        ),
        forward_sigma0_barrier_eV=max(energies) - energies[0] if has_profile else None,
        reverse_sigma0_barrier_eV=max(energies) - energies[-1] if has_profile else None,
        published_relative_profile_max_diff_eV=profile_diff,
        companion_audit_rows_reconciled=reference_rows,
    )


def checked_members(source, path):
    metadata = SOURCES[source]
    digest = new_hash(metadata["hash_type"])
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != metadata["digest"]:
        raise ValueError(f"Input checksum differs: {path}")
    return archive_members(path)


def merge_saimat_public_files(members, tree_file, selected_dir):
    tree = json.loads(tree_file.read_bytes())
    if tree["sha"] != SAIMAT_COMMIT or tree["truncated"]:
        raise ValueError("Unexpected or incomplete upstream tree")
    published = {PurePosixPath(row["path"]): row for row in tree["tree"] if row["type"] == "blob"}
    if selected_dir:
        for file in sorted(selected_dir.rglob("*")):
            if file.is_file() and wanted(file.name):
                key = PurePosixPath(file.relative_to(selected_dir).as_posix())
                members[key] = file.read_bytes()
    checked = 0
    for key, payload in members.items():
        if key.name == "audit.csv":
            continue
        blob = sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if published.get(key, {}).get("sha") != blob:
            raise ValueError(f"Git blob differs from the public version: {key}")
        checked += 1
    li_logs = [key for key in published if len(key.parts) > 2 and key.parts[0] == "data_public"
               and key.parts[1].startswith("Li") and OUTCAR.fullmatch(key.name)]
    return dict(
        upstream_commit=SAIMAT_COMMIT, verified_git_blobs=checked,
        inventoried_lithium_outcars=len(li_logs),
        inventoried_lithium_log_groups=len({key.parent.parent for key in li_logs}),
        inventoried_lithium_outcar_bytes=sum(published[key]["size"] for key in li_logs),
    )


def analyze(source, members):
    bands = {path.parent for path in members if path.name == "neb.dat"
             or (path.name == "INCAR" and "IMAGES" in vasp_parameters(members[path]))}
    logs = {band: [] for band in bands}
    for member, payload in members.items():
        if OUTCAR.fullmatch(member.name) and member.parent.parent in logs:
            band = member.parent.parent
            logs[band].append(parse_log(source, band, member, payload))
    bands = sorted(bands, key=lambda band: band.as_posix())
    return [
        row for band in bands for row in sorted(logs[band], key=lambda row: row["member"])
    ], [summarize_band(source, band, members, logs[band]) for band in bands]


def write_csv(path, records):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def shared_endpoint_account(bands):
    timed = [row for row in bands if row["band_group_verified"] and row["archived_endpoint_jobs"] == 2]
    endpoint_jobs = {}
    for row in timed:
        for side in ("a", "b"):
            key = row[f"endpoint_{side}_log_sha256"]
            cost = row[f"endpoint_{side}_declared_core_hours"]
            if endpoint_jobs.setdefault(key, cost) != cost:
                raise ValueError(f"Same endpoint log yields inconsistent costs: {key}")
    band_cost = sum(row["estimated_band_core_hours"] for row in timed)
    naive_cost = sum(row["observed_stages_estimated_core_hours"] for row in timed)
    unique_cost = band_cost + sum(endpoint_jobs.values())
    return dict(
        bands_with_both_endpoint_jobs=len(timed), endpoint_job_references=2 * len(timed),
        distinct_endpoint_jobs=len(endpoint_jobs), estimated_core_hours_per_path_sum=naive_cost,
        estimated_core_hours_after_exact_endpoint_reuse=unique_cost,
        estimated_duplicate_endpoint_core_hours=round(max(0.0, naive_cost - unique_cost), 9),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saimat", type=Path)
    parser.add_argument("--saimat-tree", type=Path)
    parser.add_argument("--saimat-extra", type=Path)
    parser.add_argument("--titanate", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = {name: getattr(args, name) for name in SOURCES if getattr(args, name)}
    if not inputs:
        parser.error("provide at least one archive")
    if args.saimat_extra and not (args.saimat_tree and args.saimat):
        parser.error("--saimat-extra requires --saimat and --saimat-tree")
    logs, bands = [], []
    upstream = {}
    for name, path in inputs.items():
        members = checked_members(name, path)
        if name == "saimat" and args.saimat_tree:
            upstream[name] = merge_saimat_public_files(members, args.saimat_tree, args.saimat_extra)
        source_logs, source_bands = analyze(name, members)
        logs.extend(source_logs)
        bands.extend(source_bands)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "outcar_timings.csv", logs)
    write_csv(args.output / "path_timing.csv", bands)
    summary = dict(
        sources={name: SOURCES[name] for name in inputs},
        upstream_verification=upstream,
        outcar_records=len(logs), archived_band_groups=len(bands),
        numeric_cost_bands=sum(row["band_group_verified"] for row in bands),
        numeric_cost_and_energy_profile=sum(row["band_group_verified"]
                                             and row["forward_sigma0_barrier_eV"] is not None
                                             for row in bands),
        source_coverage={
            name: dict(logs=sum(row["source"] == name for row in logs),
                       bands=sum(row["source"] == name for row in bands),
                       timed=sum(row["source"] == name and row["band_group_verified"]
                                 for row in bands))
            for name in inputs
        },
        shared_endpoint_cost={
            name: shared_endpoint_account([row for row in bands if row["source"] == name])
            for name in inputs
        },
    )
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
