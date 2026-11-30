"""启动级联训练。

用法：
    python run_train.py                 # 使用仓库根目录的 config.json
    python run_train.py 其他配置.json    # 使用指定配置文件

脚本会先切换到仓库根目录，保证 config 中的相对路径（data/、cache/、model/）
在任何工作目录下都能正确解析。训练完成后模型保存到配置里的 output_model
（默认 model/cascade.npz）。
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.train import _gpu_backend, main  # noqa: E402


def _device_name():
    """返回当前训练设备的可读名称。"""
    if _gpu_backend() is None:
        return "CPU（numpy 实现）"
    try:
        import torch

        return f"GPU（{torch.cuda.get_device_name(0)}）"
    except Exception:
        return "GPU"


def run(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = Path(config.get("output_model", "model/cascade.npz"))
    if not output.is_absolute():
        output = ROOT / output

    print(f"配置: {config_path}")
    print(f"设备: {_device_name()}")
    print(f"模型: {output}")
    print("开始训练（训练期间没有逐层输出）...")

    start = time.time()
    try:
        main(config)
    except KeyboardInterrupt:
        print("\n训练被中断，模型未保存。")
        return 130

    print(f"训练完成，用时 {time.time() - start:.1f} 秒")
    print(f"模型已保存: {output}")
    return 0


if __name__ == "__main__":
    # 相对路径按调用者的当前目录解析，随后统一切到仓库根目录
    if len(sys.argv) > 1:
        config_path = Path(sys.argv[1]).resolve()
    else:
        config_path = ROOT / "config.json"
    os.chdir(ROOT)
    raise SystemExit(run(config_path))
