"""Replay fixed CPU-core-hour budgets against the public titanate NEB ledger."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean


CORE_MILLISECONDS_PER_HOUR = 3_600_000
BUDGETS_H = (250, 500, 750, 1000, 1500, 2000)
ERROR_BPS = (2000, 3000)
RANDOM_DRAWS = 256
REPLAY_SALT = "public-li-neb-budget-v1"


@dataclass(frozen=True)
class PathPurchase:
    key: str
    endpoints: tuple


def to_integer_core_ms(value):
    return round(Decimal(value) * CORE_MILLISECONDS_PER_HOUR)


def load_cohort(table):
    endpoint_costs, costs, paths = {}, {}, []
    with table.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["source"] != "titanate" or row["band_group_verified"] != "True"
                    or row["archived_endpoint_jobs"] != "2"
                    or row["all_interior_report_relaxation_stop"] != "True"):
                continue
            key = row["band_id"]
            costs[key] = to_integer_core_ms(row["estimated_band_core_hours"])
            refs = []
            for side in ("a", "b"):
                ref = row[f"endpoint_{side}_log_sha256"]
                price = to_integer_core_ms(row[f"endpoint_{side}_declared_core_hours"])
                if endpoint_costs.setdefault(ref, price) != price:
                    raise ValueError(f"Inconsistent declared cost for {ref}")
                refs.append(ref)
            paths.append(PathPurchase(key, tuple(refs)))
    if len(paths) != 13 or len(costs) != 13 or len(endpoint_costs) != 16:
        raise ValueError("The public titanate cohort has changed")
    return tuple(sorted(paths, key=lambda path: path.key)), costs | endpoint_costs


def sum_cost(paths, prices, share_endpoints):
    refs = [key for path in paths for key in path.endpoints]
    charged_refs = set(refs) if share_endpoints else refs
    return sum(prices[path.key] for path in paths) + sum(prices[key] for key in charged_refs)


def buy(paths, prices, cap, share_endpoints):
    selected, paid, remaining = [], set(), list(paths)
    spent = 0
    while remaining:
        for path in remaining:
            cost = prices[path.key] + sum(prices[key] for key in path.endpoints
                                          if not share_endpoints or key not in paid)
            if spent + cost <= cap:
                selected.append(path)
                paid.update(path.endpoints)
                remaining.remove(path)
                spent += cost
                break
        else:
            break
    return tuple(selected), spent


def digest_integer(*parts):
    encoded = "|".join(map(str, (REPLAY_SALT, *parts))).encode()
    return int.from_bytes(sha256(encoded).digest()[:8], "big")


def keys(paths):
    return tuple(path.key for path in paths)


def random_draw(index, paths, costs):
    ranking = sorted(paths, key=lambda path: (digest_integer("order", index, path.key), path.key))
    stress_costs = {
        width: {key: (price * (10000 + digest_integer("cost", index, key) % (2 * width + 1) - width)
                      + 5000) // 10000 for key, price in costs.items()}
        for width in ERROR_BPS
    }
    results = []
    for budget in BUDGETS_H:
        cap = budget * CORE_MILLISECONDS_PER_HOUR
        separate, _ = buy(ranking, costs, cap, False)
        shared, spent_shared = buy(ranking, costs, cap, True)
        separate_physical = sum_cost(separate, costs, True)
        for width, estimates in stress_costs.items():
            forecast, spent_forecast = buy(ranking, estimates, cap, True)
            results.append(dict(
                draw=index, budget_h=budget, error_bps=width,
                separate_keys=keys(separate), shared_keys=keys(shared), forecast_keys=keys(forecast),
                separate_actual_core_ms=separate_physical, shared_actual_core_ms=spent_shared,
                forecast_core_ms=spent_forecast, forecast_actual_core_ms=sum_cost(forecast, costs, True),
            ))
    return results


def minimum_cost_frontier(paths, costs):
    """Calculate the exact minimum cost for every bundle size on this small cohort."""
    rows = []
    for size in range(len(paths) + 1):
        bundles = tuple(combinations(paths, size))
        row = dict(paths=size)
        for label, share in (("separate", False), ("shared", True)):
            value, bundle = min((sum_cost(selection, costs, share), keys(selection))
                                for selection in bundles)
            row[label] = dict(minimum_core_ms=value, path_keys=bundle)
        rows.append(row)
    return rows


def summarize(results, frontier):
    def max_count(cap, model):
        return max(row["paths"] for row in frontier if row[model]["minimum_core_ms"] <= cap)

    summaries = []
    for budget in BUDGETS_H:
        cap = budget * CORE_MILLISECONDS_PER_HOUR
        by_budget = [row for row in results if row["budget_h"] == budget]
        baseline = [row for row in by_budget if row["error_bps"] == ERROR_BPS[0]]
        stress = []
        for width in ERROR_BPS:
            rows = [row for row in by_budget if row["error_bps"] == width]
            stress.append(dict(
                error_bps=width,
                changed_bundle=sum(set(row["forecast_keys"]) != set(row["shared_keys"]) for row in rows),
                proposed_over_budget=sum(row["forecast_actual_core_ms"] > cap for row in rows),
                mean_path_count=mean(len(row["forecast_keys"]) for row in rows),
            ))
        summaries.append(dict(
            budget_h=budget, draws=len(baseline),
            max_path_count_separate=max_count(cap, "separate"),
            max_path_count_shared=max_count(cap, "shared"),
            mean_path_count_separate=mean(len(row["separate_keys"]) for row in baseline),
            mean_path_count_shared=mean(len(row["shared_keys"]) for row in baseline),
            shared_changed_bundle=sum(set(row["separate_keys"]) != set(row["shared_keys"])
                                      for row in baseline),
            shared_bought_more=sum(len(row["shared_keys"]) > len(row["separate_keys"])
                                   for row in baseline),
            stress=stress,
        ))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    paths, costs = load_cohort(args.ledger)
    draw = partial(random_draw, paths=paths, costs=costs)
    if args.workers == 1:
        batches = list(map(draw, range(RANDOM_DRAWS)))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            batches = list(executor.map(draw, range(RANDOM_DRAWS), chunksize=8))
    draws = [row for batch in batches for row in batch]
    frontier = minimum_cost_frontier(paths, costs)
    output = dict(
        ledger_sha256=sha256(args.ledger.read_bytes()).hexdigest(),
        cohort=keys(paths), salt=REPLAY_SALT, core_ms_per_hour=CORE_MILLISECONDS_PER_HOUR,
        draws=RANDOM_DRAWS, scenario_count=len(draws), error_bps=ERROR_BPS,
        summary=summarize(draws, frontier), minimum_cost_frontier=frontier,
        example_draw=batches[0],
    )
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
