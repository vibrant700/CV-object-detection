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

log_dir=output/logs
mkdir -p -- "$log_dir"
log_path="$log_dir/$run_name.log"
exit_path="$log_dir/$run_name.exit"
if [[ -e "$log_path" || -e "$exit_path" ]]; then
    printf '日志名已存在: %s\n' "$run_name" >&2
    exit 2
fi
exec >"$log_path" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "$exit_path"' EXIT
export TZ=Asia/Shanghai

"$python_bin" -u - "$config_path" <<'PY'
"""在训练调用边界记录日志，沿用原函数及其返回值。"""

from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch

from src import evaluate, train


def log(message):
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def run(config_path):
    """记录每次校准的最终指标、每层验收和难负样本数。"""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config["train"]
    initial_fpr = float(settings.get("initial_false_positive_rate_per_window", 1.0))
    target_fpr = float(settings["target_false_positive_rate_per_window"])
    stage_dr_factor = float(settings["per_stage_detection_target"])
    stage_fpr_factor = float(settings["per_stage_false_positive_target"])
    original_train_stage = train.train_stage
    original_validation = evaluate.evaluate_cascade_per_window
    original_mine = train.collect_hard_negatives
    original_save = train.save_cascade

    stage_number = 1
    weak_count = 0
    previous_dr, previous_fpr = 1.0, initial_fpr
    latest = None
    threshold = None
    mined = None

    def report_attempt(outcome):
        nonlocal latest
        if latest is None:
            return
        log(f"stage={stage_number} weak={weak_count} {outcome} threshold={threshold:.9g} "
            f"dr={latest.detection_rate:.9f} dr_min={previous_dr * stage_dr_factor:.9f} "
            f"fp={latest.false_positive_count} windows={latest.windows_scanned} "
            f"fpr={latest.false_positive_rate_per_window:.9f} "
            f"fpr_max={previous_fpr * stage_fpr_factor:.9f}")
        latest = None

    def train_attempt(matrix, labels, count, feature_ids):
        nonlocal weak_count
        report_attempt("retry")
        weak_count = count
        positives = int(np.count_nonzero(labels == 1))
        log(f"stage={stage_number} weak={count} train_start positives={positives} "
            f"negatives={len(labels) - positives}")
        return original_train_stage(matrix, labels, count, feature_ids)

    def validate(cascade, dataset, detector_config):
        nonlocal latest, threshold
        latest = original_validation(cascade, dataset, detector_config)
        threshold = float(cascade["stages"][-1]["stage_threshold"])
        return latest

    def mine(cascade, paths, detector_config, limit, per_image_limit, rng):
        nonlocal stage_number, previous_dr, previous_fpr, mined
        accepted = latest
        report_attempt("accepted")
        log(f"stage={stage_number} mining_start images={len(paths)} limit={limit}")
        samples = original_mine(
            cascade, paths, detector_config, limit, per_image_limit, rng
        )
        mined = len(samples)
        log(f"stage={stage_number} mining_done hard_negatives={mined}")
        previous_dr = accepted.detection_rate
        previous_fpr = accepted.false_positive_rate_per_window
        stage_number += 1
        return samples

    def save(cascade, path):
        if latest is not None:
            final_stage = len(cascade["stages"])
            reached_target = latest.false_positive_rate_per_window <= target_fpr
            report_attempt("accepted")
            log(f"stage={final_stage} mining_skipped reason={'target_fpr' if reached_target else 'end'}")
        elif mined == 0:
            log("stop_reason=no_hard_negatives")
        else:
            log(f"stop_reason=stage_limit stages={len(cascade['stages'])}")
        original_save(cascade, path)
        log(f"saved stages={len(cascade['stages'])} model={path}")

    train.train_stage = train_attempt
    evaluate.evaluate_cascade_per_window = validate
    train.collect_hard_negatives = mine
    train.save_cascade = save
    if train._gpu_backend() is None:
        raise RuntimeError("Cannot use CUDA training")
    log(f"start config={config_path} gpu={torch.cuda.get_device_name(0)}")
    try:
        train.main(config)
    except Exception as error:
        report_attempt("failed")
        log(f"stop_reason=error stage={stage_number} weak={weak_count} error={error}")
        raise
    log("finished")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
PY
