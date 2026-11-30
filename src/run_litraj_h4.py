"""Freeze and evaluate the LiTraj extra-update, sampling and path-force controls."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


SEEDS = (29, 43)
FORCE_FACTORS = {"Path-Energy": 0.0, "Path-Downweight": 0.5}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def continuation_orders(base, bundles):
    with ZipFile(base) as archive:
        plan = json.loads(archive.read("plan.json"))
        raw = archive.read("training_frames.csv")
        if sha256(raw).hexdigest() != plan["sha256"]["training_frames.csv"]:
            raise ValueError("Base training-frame index changed")
        frames = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))[:278]
    sizes = [int(row["n_atoms"]) for row in frames]
    if len(sizes) != 278:
        raise ValueError("Incomplete D0 frame index")
    base_hash = digest(base)
    control = {}
    for budget, bundle in enumerate(bundles, 1):
        with ZipFile(bundle) as archive:
            plan = json.loads(archive.read("plan.json"))
            raw = archive.read("orders.json")
        if (plan["base_sha256"], plan["path_budget"], plan["sha256"]["orders.json"]) != (
            base_hash, budget, sha256(raw).hexdigest()
        ):
            raise ValueError(f"Incorrect bundle identity for {budget} paths")
        orders = json.loads(raw)
        path_arm = plan["assignments"][0]["arm"]
        for seed in SEEDS:
            base_order = orders[str(seed)]["pure"]
            replay = orders[str(seed)]["replay"]
            path = orders[str(seed)][path_arm]
            inserted = [i for i, batch in enumerate(path) if max(batch) >= len(sizes)]
            if len(base_order) != 710 or len(path) != len(replay) or len(inserted) != 25 * budget:
                raise ValueError("Incorrect insertion budget")
            if [batch for i, batch in enumerate(replay) if i not in inserted] != base_order:
                raise ValueError("Original D0 updates differ")
            rng = np.random.default_rng([20261130, seed, budget])
            normal = [batch.copy() for batch in replay]
            eligibility = set()
            for i in inserted:
                companion, match = replay[i]
                if path[i][0] != companion or path[i][1] < 278:
                    raise ValueError("Incorrect inserted path placement")
                candidates = [j for j, size in enumerate(sizes) if size == sizes[match]]
                eligible = [j for j in candidates if j != companion]
                eligibility.add((sizes[match], len(candidates)))
                normal[i][1] = int(rng.choice(eligible))
            if eligibility != {(111, 27)} or normal == replay:
                raise ValueError("Unexpected or ineffective matched continuation sampling")
            control[f"{budget}:{seed}"] = dict(
                expected_insertion_steps=[i+1 for i in inserted],
                continuation_schedule_sha256=sha256(encoded(normal)).hexdigest(),
                continuation_second_frame_counts=dict(Counter(normal[i][1] for i in inserted)),
                replay_second_frame_counts=dict(Counter(replay[i][1] for i in inserted)),
                continuation_second_frames=[normal[i][1] for i in inserted],
            )
    return dict(base_sha256=base_hash, bundles_sha256={i: digest(p) for i, p in enumerate(bundles, 1)},
                seeds=SEEDS, force_factors=FORCE_FACTORS, eligible_frames=27,
                eligible_materials=len({row["material_id"] for row in frames if int(row["n_atoms"]) == 111}),
                continuation=control)


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def run(args):
    from run_litraj_offline_trial import score, train

    protocol = json.loads(args.protocol.read_bytes())
    if digest(args.base) != protocol["base_sha256"]:
        raise ValueError("Base training bundle differs from H4 protocol")
    order = None
    coefficient = 1.0
    replay_force_steps = None
    if args.method in ("D0-Continuation", "Replay-Energy"):
        if digest(args.bundle) != protocol["bundles_sha256"][str(args.budget)]:
            raise ValueError("Continuation is paired with the wrong Replay bundle")
        case = protocol["continuation"][f"{args.budget}:{args.seed}"]
        with ZipFile(args.bundle) as archive:
            schedules = json.loads(archive.read("orders.json"))[str(args.seed)]
        order = schedules["replay"]
        if args.method == "Replay-Energy":
            replay_force_steps = case["expected_insertion_steps"]
            steps = set(replay_force_steps)
            if (len(steps) != 25 * args.budget or sorted(steps) != replay_force_steps
                    or not all(1 <= i <= len(order) and len(order[i-1]) == 2 for i in steps)
                    or [batch for i, batch in enumerate(order, 1) if i not in steps] != schedules["pure"]):
                raise ValueError("Replay force-mask slots do not restore the original D0 schedule")
            coefficient = 0.0
            args.arm = "replay"
        else:
            for step, frame in zip(case["expected_insertion_steps"], case["continuation_second_frames"], strict=True):
                order[step-1][1] = frame
            if sha256(encoded(order)).hexdigest() != case["continuation_schedule_sha256"]:
                raise ValueError("Continuation order changed")
            args.arm = "continuation"
    else:
        if args.budget == 2:
            if digest(args.bundle) != args.hybrid_sha256:
                raise ValueError("The two-path force contrast requires the archived Hybrid bundle")
            args.arm = "path1"
        else:
            if digest(args.bundle) != protocol["bundles_sha256"]["1"]:
                raise ValueError("The single-path force contrast requires the archived single-path bundle")
            with ZipFile(args.bundle) as archive:
                assignments = json.loads(archive.read("plan.json"))["assignments"]
            row = next(row for row in assignments if row["method"] == "BVSE")
            if row["path_ids"] != "mp-27417_0_1_0_0_0":
                raise ValueError("The single-path control uses the frozen BVSE candidate")
            args.arm = row["arm"]
        coefficient = protocol["force_factors"].get(args.method, 1.0)
        if protocol["force_factors"] != FORCE_FACTORS:
            raise ValueError("The force coefficients differ from the protocol")
    args.hybrid = args.method not in ("D0-Continuation", "Replay-Energy")
    args.include_baselines = args.pure_control = False
    args.device = "cpu"
    if args.action == "score":
        score(args, arm_override={args.method: args.arm})
    else:
        benchmark = json.loads(args.matched_done.read_bytes())["identity"]
        result = train(args, order_override=order, added_force_factor=coefficient,
                       preflight=args.action == "preflight", paired_runtime=benchmark,
                       replay_force_steps=replay_force_steps)
        if result:
            print(json.dumps(result), flush=True)


def summarize(prior, output):
    reference = {}
    scores = defaultdict(dict)

    def load(path, budget=None, seed=None):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                case = budget or int(row["budget"]), seed or int(row["seed"]), row["method"]
                if case[2] == "Hybrid":
                    case = (*case[:2], "Path-Full")
                key = row["path_id"]
                truth = row["family"], float(row["DFT_forward_eV"])
                error = 1000 * abs(float(row["predicted_forward_eV"]) - truth[1])
                if (key in scores[case] or reference.setdefault(key, truth) != truth or not np.isfinite(error)
                        or not np.isclose(error, float(row["absolute_error_meV"]), atol=1e-9, rtol=0)):
                    raise ValueError(f"Invalid paired score: {case}, {key}")
                scores[case][key] = error

    load(prior)
    for budget in (1, 2):
        methods = ("D0-Continuation", *FORCE_FACTORS) if budget == 2 else ("D0-Continuation",)
        for seed in SEEDS:
            for method in methods:
                load(output / f"budget{budget}" / f"seed{seed}" / method / "score/path_scores.csv", budget, seed)
    families = defaultdict(list)
    for path, (family, _) in reference.items():
        families[family].append(path)
    if len(reference) != 62 or len(families) != 42 or any(
        values.keys() != reference.keys() for values in scores.values()
    ):
        raise ValueError("The paired score set does not cover the same 62 paths and 42 families")
    draws = np.random.default_rng(20261128).multinomial(42, np.full(42, 1/42), size=10000) / 42
    contrasts, paired = [], []
    for budget in (1, 2):
        for seed in SEEDS:
            comparisons = [("extra", "D0-Continuation", "Pure_D0"),
                           ("sampling", "Replay", "D0-Continuation")]
            comparisons.extend(("path", method, "Replay") for b, s, method in scores
                               if (b, s) == (budget, seed) and method not in (
                                   "Pure_D0", "Replay", "D0-Continuation", *FORCE_FACTORS))
            if budget == 2:
                comparisons.extend(("force", method, "Path-Full") for method in FORCE_FACTORS)
                comparisons.append(("remaining_path_effect", "Path-Energy", "Replay"))
            for effect, treatment, control in comparisons:
                target = scores[budget, seed, treatment]
                baseline = scores[budget, seed, control]
                delta = {path: target[path] - baseline[path] for path in sorted(reference)}
                family = np.array([np.mean([delta[k] for k in families[f]]) for f in sorted(families)])
                lo, hi = np.quantile(draws @ family, [.025, .975])
                common = dict(budget=budget, seed=seed, effect=effect, treatment=treatment, control=control)
                paired.extend(dict(common, path_id=k, family=reference[k][0], delta_meV=v) for k, v in delta.items())
                contrasts.append(dict(common, delta_meV=float(family.mean()),
                                      low95_meV=float(lo), high95_meV=float(hi)))
    for name, rows in (("contrasts.csv", contrasts), ("paired_path_effects.csv", paired)):
        with (output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("base", type=Path)
    freeze.add_argument("bundles", type=Path, nargs=2)
    freeze.add_argument("output", type=Path)
    summary = commands.add_parser("summarize")
    summary.add_argument("prior", type=Path)
    summary.add_argument("output", type=Path)
    for action in ("train", "preflight", "score"):
        cmd = commands.add_parser(action)
        for name in ("protocol", "base", "bundle", "receipt", "output"):
            cmd.add_argument(name, type=Path)
        cmd.add_argument("--seed", required=True, type=int, choices=SEEDS)
        cmd.add_argument("--method", required=True,
                         choices=("D0-Continuation", "Path-Full", "Replay-Energy", *FORCE_FACTORS))
        cmd.add_argument("--budget", required=True, type=int, choices=(1, 2))
        cmd.add_argument("--threads", default=2, type=int)
        cmd.add_argument("--hybrid-sha256", default="a8869e964d6f9076c92070355759a9bcc441ce46fa00a8685e826c70b840dd08")
        if action == "score":
            for name in ("panel", "reference", "runs"):
                cmd.add_argument(f"--{name}", required=True, type=Path)
        else:
            cmd.add_argument("--matched-done", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        args.output.write_bytes(encoded(continuation_orders(args.base, args.bundles)))
    elif args.action == "summarize":
        summarize(args.prior, args.output)
    else:
        run(args)


if __name__ == "__main__":
    main()
