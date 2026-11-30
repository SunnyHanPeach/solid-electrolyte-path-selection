"""Decompose archived FP-DeErr errors for the LiTraj Pure D0, Replay and Path arms."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


def load_scores(source):
    references = {}
    scores = defaultdict(dict)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            case = int(row["budget"]), int(row["seed"]), row["method"]
            path = row["path_id"]
            family = row["family"]
            reference = float(row["DFT_forward_eV"])
            prediction = float(row["predicted_forward_eV"])
            error = 1000 * (prediction - reference)
            if not np.isfinite(error) or path in scores[case] or (
                references.setdefault(path, (family, reference)) != (family, reference)
            ):
                raise ValueError(f"Nonfinite score, repeated path, or incompatible reference: {case}, {path}")
            np.testing.assert_allclose(abs(error), float(row["absolute_error_meV"]), atol=1e-9, rtol=0)
            scores[case][path] = error
    families = defaultdict(list)
    for path, (family, _) in sorted(references.items()):
        families[family].append(path)
    if len(references) != 62 or len(families) != 42 or any(
        rows.keys() != references.keys() for rows in scores.values()
    ):
        raise ValueError("The archived FP-DeErr panel is incomplete")
    expected = {1: {"Random", "BVSE", "BVSE+SOAP", "BVSE+SOAP+Activation"},
                2: {"Random", "BVSE", "SOAP", "SOAP+Activation", "Hybrid"}}
    expected_cases = {(budget, seed, method) for budget, methods in expected.items()
                      for seed in (29, 43) for method in methods | {"Pure_D0", "Replay"}}
    if scores.keys() != expected_cases:
        raise ValueError("Unexpected training-arm coverage")
    for seed in (29, 43):
        if scores[1, seed, "Pure_D0"] != scores[2, seed, "Pure_D0"]:
            raise ValueError("The budgets do not share the same 710-step control")
    return scores, families


def paired_rows(scores, families):
    for (budget, seed, method), target in sorted(scores.items()):
        if method in ("Pure_D0", "Replay"):
            continue
        pure = scores[budget, seed, "Pure_D0"]
        replay = scores[budget, seed, "Replay"]
        for family, paths in sorted(families.items()):
            for path in paths:
                pure_error, replay_error, path_error = pure[path], replay[path], target[path]
                yield dict(
                    budget=budget, seed=seed, method=method, family=family, path_id=path,
                    pure_signed_error_meV=pure_error, replay_signed_error_meV=replay_error,
                    path_signed_error_meV=path_error,
                    delta_replay_meV=abs(replay_error) - abs(pure_error),
                    delta_path_meV=abs(path_error) - abs(replay_error),
                    delta_total_meV=abs(path_error) - abs(pure_error),
                )


def summarize(paired, n_families):
    by_case = defaultdict(lambda: defaultdict(list))
    for row in paired:
        key = row["budget"], row["seed"], row["method"]
        values = [row[f"delta_{name}_meV"] for name in ("replay", "path", "total")]
        np.testing.assert_allclose(sum(values[:2]), values[2], atol=1e-9, rtol=0)
        by_case[key][row["family"]].append(values)
    draws = np.random.default_rng(20261128).multinomial(
        n_families, np.full(n_families, 1/n_families), size=10000
    ) / n_families

    def estimates(budget, seed, method, name, values):
        lo, hi = np.quantile(draws @ values, [.025, .975])
        return dict(budget=budget, seed=seed, method=method, contrast=name,
                    mean_meV=float(values.mean()), low95_meV=float(lo), high95_meV=float(hi),
                    improved_families=int((values < 0).sum()),
                    worsened_families=int((values > 0).sum()))

    seen_replay = set()
    for (budget, seed, method), groups in by_case.items():
        vectors = np.array([np.mean(groups[key], axis=0) for key in sorted(groups)])
        if (budget, seed) not in seen_replay:
            yield estimates(budget, seed, "Replay", "Replay − Pure D0", vectors[:, 0])
            seen_replay.add((budget, seed))
        yield estimates(budget, seed, method, "Path − Replay", vectors[:, 1])
        yield estimates(budget, seed, method, "Path − Pure D0", vectors[:, 2])


def write_csv(destination, rows):
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path_scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scores, families = load_scores(args.path_scores)
    paired = list(paired_rows(scores, families))
    results = list(summarize(paired, len(families)))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "paired_path_effects.csv", paired)
    write_csv(args.output / "family_macro_effects.csv", results)


if __name__ == "__main__":
    main()
