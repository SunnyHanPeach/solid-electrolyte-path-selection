#!/usr/bin/env bash
set -euo pipefail

mode=${1:?usage: queue_litraj_h4_force_control.sh preflight|run|score}
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
root=$(dirname -- "$here")
prior="$root/litraj-offline-seed29-20261129"
one="$root/litraj-overnight-20261130/one_path"
python="$prior/.venv/bin/python"
driver="$here/src/run_litraj_h4.py"
protocol="$here/results/phase_h4_litraj/protocol.json"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here/src:$prior/src"

job() {
    local action=$1 budget=$2 seed=$3 method=$4
    local bundle="$prior/trial.zip" receipt="$prior/smoke.json"
    local done="$prior/fits/seed29/replay/done.json"
    local dest="$here/budget$budget/seed$seed/$method"
    if [[ "$budget" == 1 ]]; then
        bundle="$one/trial_bundle.zip"
        receipt="$one/smoke.json"
    fi
    if [[ "$seed" == 43 ]]; then
        done="$root/litraj-offline-seed43-20261130/fits/seed43/replay/done.json"
    fi
    mkdir -p "$dest"
    local -a conf=("$protocol" "$prior/base.zip" "$bundle" "$receipt")
    local -a identity=(--budget "$budget" --seed "$seed" --method "$method")
    case "$action" in
    preflight)
        "$python" -u "$driver" preflight "${conf[@]}" "$dest/smoke" "${identity[@]}" \
            --matched-done "$done" > "$dest/preflight.log" 2>&1
        ;;
    train)
        printf '%s training %s %s %s\n' "$(date -u +%FT%TZ)" "$budget" "$seed" "$method" >> "$here/progress.log"
        nice -n 8 "$python" -u "$driver" train "${conf[@]}" "$dest/fits" "${identity[@]}" \
            --matched-done "$done" > "$dest/training.log" 2>&1
        printf '%s trained %s %s %s\n' "$(date -u +%FT%TZ)" "$budget" "$seed" "$method" >> "$here/progress.log"
        ;;
    score)
        nice -n 8 "$python" -u "$driver" score "${conf[@]}" "$dest/score" "${identity[@]}" --threads 4 \
            --runs "$dest/fits" --panel "$prior/results/public_neb_panel/panel_paths.csv" \
            --reference "$prior/fp_reference.json.gz" > "$dest/score.log" 2>&1
        printf '%s scored %s %s %s\n' "$(date -u +%FT%TZ)" "$budget" "$seed" "$method" >> "$here/progress.log"
        ;;
    esac
}

wave() {
    local action=$1 spec budget method seed pid failed=0
    shift
    local -a pids=()
    for spec in "$@"; do
        read -r budget method <<< "$spec"
        for seed in 29 43; do
            job "$action" "$budget" "$seed" "$method" &
            pids+=("$!")
        done
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    test "$failed" -eq 0
}

first=("2 Replay-Energy" "1 Replay-Energy")
second=("1 Path-Energy" "1 Path-Downweight")
case "$mode" in
preflight)
    wave preflight "${first[@]}"
    wave preflight "${second[@]}"
    date -u +%FT%TZ > "$here/preflight.passed"
    ;;
run|score)
    test -s "$here/preflight.passed"
    exec 9>"$here/queue.lock"
    flock -n 9
    trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$here/final.status"; exit "$rc"' EXIT
    if [[ "$mode" == run ]]; then
        wave train "${first[@]}"
        wave train "${second[@]}"
    fi
    for spec in "${first[@]}" "${second[@]}"; do
        wave score "$spec"
    done
    ;;
*)
    exit 2
    ;;
esac
