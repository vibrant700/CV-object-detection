"""带日志的训练入口（Windows/PowerShell 可直接运行）。

用法：
    python scripts/training/run_cascade_logged.py CONFIG RUN_NAME

日志由 src.progress 统一输出：同时写标准输出和
output/logs/RUN_NAME.log；退出码写入 RUN_NAME.exit。
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))

import torch

from src import progress, train


def run(config_path, log_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if train._gpu_backend() is None:
        raise RuntimeError("Cannot use CUDA training")
    progress.configure(log_path)
    progress.log(
        f"start config={config_path} gpu={torch.cuda.get_device_name(0)}"
    )
    try:
        train.main(config)
    except Exception as error:
        progress.log(f"stop reason=error error={error}")
        progress.log(traceback.format_exc())
        raise
    else:
        progress.log("finished")
    finally:
        progress.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run_name")
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    log_dir = WORKSPACE / "output/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.run_name}.log"
    exit_path = log_dir / f"{args.run_name}.exit"
    if log_path.exists() or exit_path.exists():
        print(f"日志名已存在: {args.run_name}", file=sys.stderr)
        return 2

    os.chdir(WORKSPACE)
    code = 0
    try:
        run(config_path, log_path)
    except Exception:
        code = 1
    exit_path.write_text(f"{code}\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
