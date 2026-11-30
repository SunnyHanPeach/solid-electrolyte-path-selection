#!/usr/bin/env bash
set -euo pipefail
mode=${1:?usage: queue_litraj_g1.sh start|run|score}
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
cloud=$(dirname -- "$here")
prior="$cloud/litraj-offline-seed29-20261129"
seed43="$cloud/litraj-offline-seed43-20261130"
overnight="$cloud/litraj-overnight-20261130"
python="$prior/.venv/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here/src:$prior/src"

stamp() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" >> "$here/progress.log"
}

job() {
    local action=$1 budget=$2 seed=$3 run=$4
    local spec="$prior" path_spec="$prior/combined_budget2" replay_file=trial.zip
    local old="$prior/fits/seed$seed/replay" output="$here/results/budget$budget/seed$seed"
    local -a options=()
    if [[ "$seed" == 43 ]]; then
        old="$seed43/fits/seed$seed/replay"
    fi
    if [[ "$budget" == 1 ]]; then
        spec="$overnight/one_path"
        path_spec="$spec"
        replay_file=trial_bundle.zip
        old="$overnight/results/fits_one/seed$seed/replay"
    fi
    if [[ "$run" == smoke ]]; then
        output="$here/smoke"
        options+=(--smoke)
    fi
    mkdir -p "$output"
    stamp "$run" "$action-start" "$budget" "$seed"
    nice -n 8 "$python" -u "$here/src/run_litraj_g1.py" "$action" "$prior/base.zip" \
        "$path_spec/trial_bundle.zip" "$path_spec/smoke.json" "$spec/$replay_file" "$spec/smoke.json" \
        "$old/restart.pt" "$old/training.csv" "$prior/results/public_neb_panel/panel_paths.csv" \
        "$prior/fp_reference.json.gz" "$output" --seed "$seed" --budget "$budget" "${options[@]}" \
        > "$output/$action.log" 2>&1
    stamp "$run" "$action-done" "$budget" "$seed"
}

four() {
    local action=$1 budget seed pid failed=0
    local -a pids=()
    for budget in 1 2; do
        for seed in 29 43; do
            job "$action" "$budget" "$seed" full &
            pids+=("$!")
        done
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    test "$failed" -eq 0
}

exec 9>"$here/queue.lock"
flock -n 9
trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$here/final.status"; exit "$rc"' EXIT
case "$mode" in
start)
    job probe 2 29 smoke
    job score 2 29 smoke
    date -u +%FT%TZ > "$here/preflight.passed"
    four probe
    four score
    ;;
run)
    test -s "$here/preflight.passed"
    four probe
    four score
    ;;
score)
    test -s "$here/preflight.passed"
    four score
    ;;
*)
    exit 2
    ;;
esac
