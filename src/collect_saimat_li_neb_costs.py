"""Verify and audit the public SAI-MAT lithium OUTCAR files at a fixed Git commit."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
from hashlib import sha1
import json
from pathlib import Path, PurePosixPath
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from audit_public_li_neb_timing import OUTCAR, SAIMAT_COMMIT, parse_log, summarize_band, write_csv


REPOSITORY = "sai-mat-group/migration-barriers-project-public"
TREE_URL = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{SAIMAT_COMMIT}?recursive=1"
RAW_BASE = f"https://raw.githubusercontent.com/{REPOSITORY}/{SAIMAT_COMMIT}"


def fetch(url):
    request = Request(url, headers={"User-Agent": "lithium-neb-cost-audit"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                return response.read()
        except (URLError, OSError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def git_blob_sha(payload):
    return sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def get_file(entry, cache):
    relative = PurePosixPath(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unexpected public tree path {relative}")
    destination = cache.joinpath(*relative.parts)
    if (destination.is_file() and destination.stat().st_size == entry["size"]
            and git_blob_sha(destination.read_bytes()) == entry["sha"]):
        return relative
    payload = fetch(f"{RAW_BASE}/{quote(relative.as_posix())}")
    if len(payload) != entry["size"] or git_blob_sha(payload) != entry["sha"]:
        raise ValueError(f"Public file checksum differs: {relative}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name + ".partial")
    pending.write_bytes(payload)
    pending.replace(destination)
    return relative


def audit(group, cache):
    band, available = group
    inputs = {}
    logs = []
    for name in available:
        data = cache.joinpath(*name.parts).read_bytes()
        if OUTCAR.fullmatch(name.name):
            logs.append(parse_log("saimat", band, name, data))
        else:
            inputs[name] = data
    return logs, summarize_band("saimat", band, inputs, logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--io-workers", type=int, default=8)
    parser.add_argument("--cpu-workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(fetch(TREE_URL))
    if manifest["sha"] != SAIMAT_COMMIT or manifest["truncated"]:
        raise ValueError("GitHub tree differs from the frozen source")
    blobs = {PurePosixPath(row["path"]): row for row in manifest["tree"] if row["type"] == "blob"}
    raw_logs = {path for path in blobs if len(path.parts) >= 4 and path.parts[0] == "data_public"
                and path.parts[1].startswith("Li") and OUTCAR.fullmatch(path.name)}
    bands = sorted({path.parent.parent for path in raw_logs})
    wanted = sorted(raw_logs | {band / "INCAR" for band in bands if band / "INCAR" in blobs})
    (args.output / "requested_public_files.json").write_text(
        json.dumps([blobs[key] for key in wanted], indent=2) + "\n", encoding="utf-8")
    print(f"Frozen tree {SAIMAT_COMMIT}: {len(raw_logs)} OUTCAR files, {len(bands)} groups.", flush=True)
    successes, failures = set(), []
    with ThreadPoolExecutor(max_workers=args.io_workers) as executor:
        jobs = {executor.submit(get_file, blobs[path], args.cache): path for path in wanted}
        for count, future in enumerate(as_completed(jobs), 1):
            try:
                successes.add(future.result())
            except (URLError, OSError, ValueError) as error:
                failures.append(dict(path=jobs[future].as_posix(), error=str(error)))
            if count % 20 == 0 or count == len(jobs):
                print(f"Source files {count}/{len(jobs)}, {len(failures)} failed", flush=True)
    groups = [(band, sorted(key for key in successes if key.parent.parent == band
                           or key == band / "INCAR")) for band in bands]
    groups = [(band, paths) for band, paths in groups if any(OUTCAR.fullmatch(p.name) for p in paths)]
    if not groups:
        raise RuntimeError("No raw logs passed source verification")
    logs, paths = [], []
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as executor:
        for count, (rows, record) in enumerate(executor.map(partial(audit, cache=args.cache), groups), 1):
            logs.extend(rows)
            paths.append(record)
            if count % 5 == 0 or count == len(groups):
                print(f"Audited {count}/{len(groups)} path groups", flush=True)
    write_csv(args.output / "outcar_timings.csv", logs)
    write_csv(args.output / "path_timing.csv", paths)
    summary = dict(
        source_commit=SAIMAT_COMMIT, requested_logs=len(raw_logs), verified_logs=len(logs),
        requested_groups=len(bands), parsed_groups=len(paths),
        grouped_band_costs=sum(row["band_group_verified"] for row in paths),
        grouped_costs_with_both_endpoints=sum(
            row["band_group_verified"] and row["archived_endpoint_jobs"] == 2 for row in paths
        ),
        failures=failures,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
