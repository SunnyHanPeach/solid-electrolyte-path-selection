"""Independently replay purchasing on another fully timed public NEB cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from replay_public_li_neb_budget import (
    CORE_MILLISECONDS_PER_HOUR, PathPurchase, buy, digest_integer, keys, sum_cost,
    to_integer_core_ms,
)


CAP_MULTIPLIERS = (0.5, 1, 1.5, 2, 3, 5)
DRAWS = 512


def cohort(ledger, source):
    costs, paths = {}, []
    with ledger.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["source"] != source or row["band_group_verified"] != "True"
                    or row["archived_endpoint_jobs"] != "2"
                    or row["all_interior_report_relaxation_stop"] != "True"):
                continue
            key = row["band_id"]
            endpoints = tuple(row[f"endpoint_{side}_log_sha256"] for side in ("a", "b"))
            paths.append(PathPurchase(key, endpoints))
            costs[key] = to_integer_core_ms(row["estimated_band_core_hours"])
            for side, ref in zip(("a", "b"), endpoints):
                value = to_integer_core_ms(row[f"endpoint_{side}_declared_core_hours"])
                if costs.setdefault(ref, value) != value:
                    raise ValueError("Conflicting archived endpoint costs")
    if not 4 <= len(paths) <= 20:
        raise ValueError("This exact replay supports between four and twenty validated paths")
    return tuple(sorted(paths, key=lambda path: path.key)), costs


def frontier(size, paths, costs):
    best = {False: (float("inf"), ()), True: (float("inf"), ())}
    for bundle in combinations(paths, size):
        for shared, prior in best.items():
            candidate_cost = sum_cost(bundle, costs, shared)
            if candidate_cost < prior[0]:
                best[shared] = candidate_cost, keys(bundle)
    return dict(paths=size,
                separate_cost_core_ms=best[False][0], separate_paths=best[False][1],
                shared_cost_core_ms=best[True][0], shared_paths=best[True][1])


def budget_result(cap, exact, paths, costs):
    changed, more, fewer = 0, 0, 0
    for i in range(DRAWS):
        order = sorted(paths, key=lambda path: (digest_integer("external-neb", i, path.key), path.key))
        separate, _ = buy(order, costs, cap, False)
        shared, _ = buy(order, costs, cap, True)
        changed += set(separate) != set(shared)
        more += len(shared) > len(separate)
        fewer += len(shared) < len(separate)
    return dict(
        cap_core_hours=cap / CORE_MILLISECONDS_PER_HOUR,
        exact_capacity_separate=max(row["paths"] for row in exact if row["separate_cost_core_ms"] <= cap),
        exact_capacity_shared=max(row["paths"] for row in exact if row["shared_cost_core_ms"] <= cap),
        random_draws=DRAWS, changed_bundles=changed, more_paths=more, fewer_paths=fewer,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("source")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths, costs = cohort(args.ledger, args.source)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        exact = list(executor.map(partial(frontier, paths=paths, costs=costs), range(len(paths) + 1)))
    typical = median(sum_cost((path,), costs, False) for path in paths)
    caps = [round(multiplier * typical / CORE_MILLISECONDS_PER_HOUR) * CORE_MILLISECONDS_PER_HOUR
            for multiplier in CAP_MULTIPLIERS]
    verified_endpoints = {ref for path in paths for ref in path.endpoints}
    result = dict(source=args.source, verified_paths=len(paths), subsets=2**len(paths),
                  unique_endpoint_jobs=len(verified_endpoints), endpoint_references=2*len(paths),
                  cap_multipliers=CAP_MULTIPLIERS, capacity_frontier=exact,
                  budgets=[budget_result(cap, exact, paths, costs) for cap in caps])
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"{len(paths)} paths, {2**len(paths)} combinations", flush=True)


if __name__ == "__main__":
    main()
