#!/usr/bin/env bash
set -euo pipefail

mode=${1:?usage: queue_litraj_h4.sh preflight|run}
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
root=$(dirname -- "$here")
prior="$root/litraj-offline-seed29-20261129"
overnight="$root/litraj-overnight-20261130"
python="$prior/.venv/bin/python"
driver="$here/src/run_litraj_h4.py"
protocol="$here/results/phase_h4_litraj/protocol.json"
baseline="$prior/fits/seed29/replay/done.json"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here/src:$prior/src"

job() {
    local budget=$1 seed=$2 method=$3 bundle receipt destination
    destination="$here/budget$budget/seed$seed/$method"
    mkdir -p "$destination"
    if [[ "$method" != D0-Continuation ]]; then
        bundle="$prior/combined_budget2/trial_bundle.zip"
        receipt="$prior/combined_budget2/smoke.json"
    elif [[ "$budget" == 1 ]]; then
        bundle="$overnight/one_path/trial_bundle.zip"
        receipt="$overnight/one_path/smoke.json"
    else
        bundle="$prior/trial.zip"
        receipt="$prior/smoke.json"
    fi
    local matched="$baseline"
    if [[ "$seed" == 43 ]]; then
        matched="$root/litraj-offline-seed43-20261130/fits/seed43/replay/done.json"
    fi
    local -a inputs=("$protocol" "$prior/base.zip" "$bundle" "$receipt")
    local -a identity=(--budget "$budget" --seed "$seed" --method "$method")
    if [[ "$mode" == preflight ]]; then
        "$python" -u "$driver" preflight "${inputs[@]}" "$destination/smoke" "${identity[@]}" \
            --matched-done "$matched" > "$destination/preflight.log" 2>&1
        return
    fi
    printf 'running %s %s %s\n' "$budget" "$seed" "$method" >> "$here/progress.log"
    nice -n 8 "$python" -u "$driver" train "${inputs[@]}" "$destination/fits" "${identity[@]}" \
        --matched-done "$matched" > "$destination/training.log" 2>&1
    printf 'trained %s %s %s\n' "$budget" "$seed" "$method" >> "$here/progress.log"
}

case "$mode" in
preflight)
    "$python" "$driver" freeze "$prior/base.zip" "$overnight/one_path/trial_bundle.zip" \
        "$prior/trial.zip" "$here/protocol.recomputed.json"
    cmp -- "$protocol" "$here/protocol.recomputed.json"
    for seed in 29 43; do
        job 2 "$seed" Path-Energy
    done
    date -u +%FT%TZ > "$here/preflight.passed"
    ;;
run)
    test -s "$here/preflight.passed"
    # Run one independent seed per queue. Each wave uses at most four two-thread workers.
    exec 9>"$here/queue.lock"
    flock -n 9
    trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$here/final.status"; exit "$rc"' EXIT
    for seed in 29 43; do
        job 1 "$seed" D0-Continuation & p1=$!
        job 2 "$seed" D0-Continuation & p2=$!
        job 2 "$seed" Path-Energy & p3=$!
        job 2 "$seed" Path-Downweight & p4=$!
        failed=0
        for pid in "$p1" "$p2" "$p3" "$p4"; do
            wait "$pid" || failed=1
        done
        test "$failed" -eq 0
    done
    for seed in 29 43; do
        for budget in 1 2; do
            for method in D0-Continuation Path-Energy Path-Downweight; do
                if [[ "$budget" == 1 && "$method" != D0-Continuation ]]; then continue; fi
                destination="$here/budget$budget/seed$seed/$method"
                bundle="$prior/combined_budget2/trial_bundle.zip"
                receipt="$prior/combined_budget2/smoke.json"
                if [[ "$method" == D0-Continuation && "$budget" == 1 ]]; then
                    bundle="$overnight/one_path/trial_bundle.zip"
                    receipt="$overnight/one_path/smoke.json"
                elif [[ "$method" == D0-Continuation ]]; then
                    bundle="$prior/trial.zip"
                    receipt="$prior/smoke.json"
                fi
                nice -n 8 "$python" -u "$driver" score "$protocol" "$prior/base.zip" "$bundle" "$receipt" \
                    "$destination/score" --budget "$budget" --seed "$seed" --method "$method" --threads 4 \
                    --runs "$destination/fits" --panel "$prior/results/public_neb_panel/panel_paths.csv" \
                    --reference "$prior/fp_reference.json.gz" > "$destination/score.log" 2>&1
                printf 'scored %s %s %s\n' "$budget" "$seed" "$method" >> "$here/progress.log"
            done
        done
    done
    "$python" "$driver" summarize "$overnight/results/path_scores.csv" "$here"
    ;;
*)
    exit 2
    ;;
esac
