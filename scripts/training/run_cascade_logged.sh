#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    printf '用法: %s PYTHON CONFIG RUN_NAME\n' "$0" >&2
    exit 2
fi

python_bin=$1
config_path=$2
run_name=$3
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$workspace"

exec "$python_bin" scripts/training/run_cascade_logged.py "$config_path" "$run_name"
