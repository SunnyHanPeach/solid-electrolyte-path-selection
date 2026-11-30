#!/usr/bin/env bash
set -euo pipefail
mode=${1:?usage: queue_litraj_g2.sh smoke|run}
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
cloud=$(dirname -- "$here")
prior="$cloud/litraj-offline-seed29-20261129"
later="$cloud/litraj-offline-seed43-20261130"
hybrid="$prior/combined_budget2"
python="$prior/.venv/bin/python"
protocol="$here/results/phase_g2_litraj/frozen_batches.json"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here/src:$prior/src"

probe() {
    local action=$1 seed=$2 scope=$3
    local replay="$prior/fits/seed$seed/replay" output="$here/results/seed$seed"
    local threads=2
    local -a options=()
    if [[ "$seed" == 43 ]]; then replay="$later/fits/seed$seed/replay"; fi
    if [[ "$scope" == smoke ]]; then output="$here/smoke"; options+=(--smoke); fi
    if [[ "$action" == score ]]; then threads=4; fi
    mkdir -p "$output"
    printf '%s %s %s-start %s\n' "$(date -u +%FT%TZ)" "$scope" "$action" "$seed" >> "$here/progress.log"
    nice -n 8 "$python" -u "$here/src/run_litraj_g2.py" "$action" "$protocol" "$prior/base.zip" \
        "$hybrid/trial_bundle.zip" "$hybrid/smoke.json" "$prior/trial.zip" "$prior/smoke.json" \
        "$replay/restart.pt" "$replay/training.csv" "$prior/results/public_neb_panel/panel_paths.csv" \
        "$prior/fp_reference.json.gz" "$output" --seed "$seed" --threads "$threads" "${options[@]}" \
        > "$output/$action.log" 2>&1
    printf '%s %s %s-done %s\n' "$(date -u +%FT%TZ)" "$scope" "$action" "$seed" >> "$here/progress.log"
}

exec 9>"$here/queue.lock"
flock -n 9
trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$here/final.status"; exit "$rc"' EXIT
case "$mode" in
smoke)
    if [[ -s "$here/preflight.passed" && -s "$here/smoke/contrasts.csv" ]]; then
        exit 0
    fi
    probe probe 29 smoke
    probe score 29 smoke
    date -u +%FT%TZ > "$here/preflight.passed"
    ;;
run)
    test -s "$here/preflight.passed"
    for action in probe score; do
        failed=0
        probe "$action" 29 full & one=$!
        probe "$action" 43 full & two=$!
        wait "$one" || failed=1
        wait "$two" || failed=1
        test "$failed" -eq 0
    done
    ;;
*)
    exit 2
    ;;
esac
