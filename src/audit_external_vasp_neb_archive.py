"""Stream a public VASP archive into a job-level lithium migration audit."""

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path, PurePosixPath
import tarfile
from zipfile import ZipFile, is_zipfile

from audit_public_li_neb_timing import OUTCAR, SOURCES, parse_log, summarize_band, write_csv


ARCHIVE_SOURCES = {
    "cambridge": "https://doi.org/10.17863/CAM.51613",
    "bath": "https://doi.org/10.15125/BATH-00438",
}
MAX_LOG_BYTES = 160 * 1024**2


def archive_records(path, skipped):
    if is_zipfile(path):
        with ZipFile(path) as archive:
            for item in archive.infolist():
                name = PurePosixPath(item.filename)
                if not item.is_dir() and wanted(name):
                    if item.file_size > MAX_LOG_BYTES:
                        skipped.append(dict(member=name.as_posix(), bytes=item.file_size))
                    else:
                        yield name, archive.read(item)
    else:
        with tarfile.open(path, "r|*") as archive:
            for item in archive:
                name = PurePosixPath(item.name)
                if item.isfile() and wanted(name):
                    if item.size > MAX_LOG_BYTES:
                        skipped.append(dict(member=name.as_posix(), bytes=item.size))
                    else:
                        yield name, archive.extractfile(item).read()


def wanted(name):
    return name.name in {"INCAR", "neb.dat"} or OUTCAR.fullmatch(name.name)


def group_logs(source, archive, workers, skipped):
    logs, attached = defaultdict(list), {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = set()
        for name, data in archive_records(archive, skipped):
            if not OUTCAR.fullmatch(name.name):
                attached[name] = data
                continue
            stage = name.parent.name.lower()
            band = name.parent.parent if stage.isdigit() or stage in {"initial", "final"} else name.parent
            pending.add(executor.submit(parse_log, source, band, name, data))
            if len(pending) >= 2 * workers:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    log = future.result()
                    logs[PurePosixPath(log["band_id"])].append(log)
        for future in pending:
            log = future.result()
            logs[PurePosixPath(log["band_id"])].append(log)
    return logs, attached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=ARCHIVE_SOURCES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    SOURCES[args.source] = {"url": ARCHIVE_SOURCES[args.source]}
    args.output.mkdir(parents=True, exist_ok=True)
    skipped = []
    logs, attached = group_logs(args.source, args.archive, args.workers, skipped)
    if not logs:
        raise SystemExit("No recognized OUTCAR files")
    bands = [summarize_band(args.source, band, attached, logs[band]) for band in sorted(logs)]
    write_csv(args.output / "path_timing.csv", bands)
    write_csv(args.output / "outcar_timings.csv", [row for band in sorted(logs)
              for row in sorted(logs[band], key=lambda row: row["member"])])
    summary = dict(
        source=args.source, source_url=ARCHIVE_SOURCES[args.source],
        logs=sum(map(len, logs.values())), group_count=len(bands),
        grouped_band_costs=sum(row["band_group_verified"] for row in bands),
        groups_with_both_endpoint_jobs=sum(
            row["band_group_verified"] and row["archived_endpoint_jobs"] == 2 for row in bands
        ),
        skipped_large_logs=skipped,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
