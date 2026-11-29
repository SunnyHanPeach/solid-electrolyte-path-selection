"""Resume a known-length public archive through verified byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen


PART_BYTES = 16 * 1024**2
BUFFER_BYTES = 512 * 1024


def retrieve(item, url, total, parts):
    start, end = item
    path = parts / f"{start:014d}-{end:014d}.part"
    expected = end - start + 1
    for attempt in range(4):
        have = path.stat().st_size if path.exists() else 0
        if have == expected:
            return path
        if not 0 <= have < expected:
            raise ValueError(f"Invalid saved range length: {path}")
        position = start + have
        request = Request(url, headers={
            "Range": f"bytes={position}-{end}", "Accept-Encoding": "identity",
            "User-Agent": "public-neb-archive-audit",
        })
        try:
            with urlopen(request, timeout=90) as response:
                if response.status != 206 or response.headers.get("Content-Range") != (
                    f"bytes {position}-{end}/{total}"
                ):
                    raise ValueError("The server did not return the requested public byte range")
                with path.open("ab") as handle:
                    shutil.copyfileobj(response, handle, length=BUFFER_BYTES)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)
    if not path.exists() or path.stat().st_size != expected:
        raise ValueError(f"Incomplete range after retries: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("bytes", type=int)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.destination.exists() or not args.url.startswith("https://"):
        raise ValueError("Expected a new destination and a public HTTPS source")
    have = args.prefix.stat().st_size if args.prefix.exists() else 0
    if not 0 <= have <= args.bytes:
        raise ValueError("Existing prefix differs from the requested size")
    parts = args.destination.with_suffix(args.destination.suffix + ".parts")
    parts.mkdir(exist_ok=True)
    intervals = [(offset, min(args.bytes - 1, offset + PART_BYTES - 1))
                 for offset in range(have, args.bytes, PART_BYTES)]
    print(f"Preserved {have} bytes, {len(intervals)} verified ranges queued.", flush=True)
    paths = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(retrieve, item, args.url, args.bytes, parts): item
                   for item in intervals}
        for count, future in enumerate(as_completed(pending), 1):
            paths[pending[future][0]] = future.result()
            if count % 5 == 0 or count == len(intervals):
                print(f"Verified range sizes {count}/{len(intervals)}", flush=True)
    if args.prefix.exists() and args.prefix.stat().st_size != have:
        raise ValueError("The retained prefix changed during download")
    staged = args.destination.with_name(args.destination.name + ".assembling")
    result = sha256()
    with staged.open("xb") as output:
        for item in ([args.prefix] if have else []) + [paths[key] for key in sorted(paths)]:
            with item.open("rb") as data:
                while chunk := data.read(BUFFER_BYTES):
                    result.update(chunk)
                    output.write(chunk)
    if staged.stat().st_size != args.bytes:
        raise ValueError("Assembled public archive size differs")
    staged.replace(args.destination)
    checksum = args.destination.with_name(args.destination.name + ".sha256")
    checksum.write_text(f"{result.hexdigest()}  {args.destination.name}\n", encoding="ascii")
    print(f"{args.bytes} bytes; SHA-256 {result.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
