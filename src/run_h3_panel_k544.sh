#!/usr/bin/env bash
# Keep the WSL caller open for the lifetime of the two sequential SCFs.
set -euo pipefail
src=$(dirname -- "$(realpath -- "$0")")
case_dir=$(realpath -- "$1")
audit=$(realpath -- "$2")
seed=$(realpath -- "$3")
reference="$case_dir/dense_pair_validation/summary.json"
out="$case_dir/k544_confirmation_01"
exec 7>>"$case_dir/.k544_confirmation.lock"
flock -n 7
if pgrep -x pw.x >/dev/null; then
    echo "Another local QE calculation is active" >&2
    exit 1
fi
expected=$(awk 'NF == 2 && $2 ~ /\/pw\.x$/ {print $1}' "$case_dir/dense_pair_01/started/receipt")
actual=$(sha256sum "$(command -v pw.x)" | cut -d' ' -f1)
[[ -n "$expected" && "$actual" == "$expected" ]]
python3 "$src/prepare_h3_panel_k544.py" "$case_dir" "$out"
cd "$out"
export QE_RANKS=8 QE_POOLS=2 QE_CONCURRENT_JOBS=1
bash "$src/run_h3_panel_scf_cpu.sh" run k_dense_a k_dense_middle
python3 "$src/audit_h3_panel_anchor_checks.py" dense-pair "$out" "$audit" "$seed" "$out/validation" \
    --dense-source "$out" --reference-summary "$reference"
