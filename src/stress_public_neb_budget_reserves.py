"""Compare public-cost purchasing under explicit overrun scenarios."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import itertools
import json
import math
from pathlib import Path

import numpy as np

from replay_public_li_neb_budget import BUDGETS_H, CORE_MILLISECONDS_PER_HOUR, load_cohort


COEFFICIENTS_OF_VARIATION = (0.20, 0.30)
CORRELATIONS = (0.0, 0.35, 0.65)
DEVELOPMENT_DRAWS = 4096
EVALUATION_DRAWS = 8192
CONFIDENCE = 0.95


def bundles_and_jobs(paths, costs):
    jobs = tuple(sorted(costs))
    indices = {key: i for i, key in enumerate(jobs)}
    combinations = tuple(
        selection for size in range(len(paths) + 1) for selection in itertools.combinations(paths, size)
    )
    design = np.zeros((len(jobs), len(combinations)), dtype=np.float32)
    for column, bundle in enumerate(combinations):
        charged = {item.key for item in bundle} | {ref for item in bundle for ref in item.endpoints}
        design[[indices[key] for key in charged], column] = 1.0
    nominal = np.asarray([costs[key] / CORE_MILLISECONDS_PER_HOUR for key in jobs], dtype=np.float32)
    return combinations, design, nominal


def realized_prices(rng, size, nominal, cv, correlation):
    independent = rng.standard_normal((size, nominal.size), dtype=np.float32)
    common = rng.standard_normal((size, 1), dtype=np.float32)
    noise = math.sqrt(correlation) * common + math.sqrt(1.0 - correlation) * independent
    scale = math.sqrt(math.log1p(cv**2))
    return nominal * np.exp(scale * noise - 0.5 * scale**2)


def run_case(case, combinations, design, nominal):
    index, cv, correlation = case
    development = np.random.default_rng(2026112901 + index)
    evaluation = np.random.default_rng(2026112991 + index)
    nominal_bundle = nominal @ design
    realized_development = realized_prices(development, DEVELOPMENT_DRAWS, nominal, cv, correlation)
    # Chunk the bundles to bound memory while preserving exact per-bundle quantiles.
    high_quantiles = np.concatenate([
        np.quantile(realized_development @ columns, CONFIDENCE, axis=0, method="higher")
        for columns in np.array_split(design, 16, axis=1)
    ])
    realized_evaluation = realized_prices(evaluation, EVALUATION_DRAWS, nominal, cv, correlation)
    ranked = sorted(range(len(combinations)),
                    key=lambda i: (-len(combinations[i]), nominal_bundle[i], i))
    result = []
    for cap in BUDGETS_H:
        for policy, charged in (
            ("point_estimate", nominal_bundle),
            ("reserve_10_percent_of_budget", nominal_bundle / 0.90),
            ("reserve_20_percent_of_budget", nominal_bundle / 0.80),
            ("empirical_95_percent_cost_quantile", high_quantiles),
        ):
            chosen = next(i for i in ranked if charged[i] <= cap)
            realized = realized_evaluation @ design[:, chosen]
            result.append(dict(
                cv=cv, log_cost_correlation=correlation, budget_core_hours=cap, policy=policy,
                selected_paths=len(combinations[chosen]),
                path_ids=[path.key for path in combinations[chosen]],
                nominal_core_hours=float(nominal_bundle[chosen]),
                development_p95_core_hours=float(high_quantiles[chosen]),
                evaluation_overrun_count=int((realized > cap).sum()),
                evaluation_overrun_fraction=float(np.mean(realized > cap)),
                evaluation_p95_core_hours=float(np.quantile(realized, 0.95, method="higher")),
            ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    combinations, design, nominal = bundles_and_jobs(*load_cohort(args.ledger))
    indexed = ((index, *case) for index, case in enumerate(
        itertools.product(COEFFICIENTS_OF_VARIATION, CORRELATIONS)))
    run = partial(run_case, combinations=combinations, design=design, nominal=nominal)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        result = [row for group in executor.map(run, indexed) for row in group]
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(dict(
            basis="Counterfactual mean-preserving correlated lognormal cost scenarios",
            development_draws=DEVELOPMENT_DRAWS, evaluation_draws=EVALUATION_DRAWS,
            confidence=CONFIDENCE, subset_count=len(combinations), results=result,
        ), handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"{len(result)} budget/policy/scenario rows, {len(combinations)} subsets", flush=True)


if __name__ == "__main__":
    main()
