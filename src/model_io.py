"""级联模型与断点续训状态的序列化。

train 负责写入模型和检查点，detect 负责加载模型；
两侧共用这里的 npz 键格式，避免编码/解码逻辑重复。
本模块只依赖 numpy 和 pathlib。
"""

from pathlib import Path

import numpy as np


# 一、级联模型编解码


def _cascade_arrays(cascade):
    """把级联模型编码成 npz 键值对（save_cascade 与 save_checkpoint 共用）。"""
    stages = cascade["stages"]
    arrays = {
        "stage_count": np.int64(len(stages)),
        "base_size": np.int32(cascade["base_size"]),
        "feature_table_version": np.array(cascade["feature_table_version"]),
        "feature_table_feature_count": np.int64(cascade["feature_table_feature_count"]),
        "feature_table_sha256": np.array(cascade["feature_table_sha256"]),
    }
    for i, stage in enumerate(stages):
        arrays[f"stage_{i}_feature_ids"] = np.asarray(
            stage["feature_ids"], dtype=np.int64
        )
        arrays[f"stage_{i}_polarities"] = np.asarray(stage["polarities"], dtype=np.int8)
        arrays[f"stage_{i}_thresholds"] = np.asarray(
            stage["thresholds"], dtype=np.float32
        )
        arrays[f"stage_{i}_alphas"] = np.asarray(stage["alphas"], dtype=np.float32)
        arrays[f"stage_{i}_threshold"] = np.float64(stage["stage_threshold"])
    return arrays


def decode_cascade(npz):
    """从 npz 键值对还原 cascade 字典。"""
    stage_count = int(npz["stage_count"].item())
    stages = [
        {
            "feature_ids": np.asarray(
                npz[f"stage_{i}_feature_ids"], dtype=np.int64
            ),
            "polarities": np.asarray(npz[f"stage_{i}_polarities"], dtype=np.int8),
            "thresholds": np.asarray(
                npz[f"stage_{i}_thresholds"], dtype=np.float32
            ),
            "alphas": np.asarray(npz[f"stage_{i}_alphas"], dtype=np.float32),
            "stage_threshold": float(npz[f"stage_{i}_threshold"].item()),
        }
        for i in range(stage_count)
    ]
    return {
        "base_size": int(npz["base_size"].item()),
        "feature_table_version": str(npz["feature_table_version"].item()),
        "feature_table_feature_count": int(
            npz["feature_table_feature_count"].item()
        ),
        "feature_table_sha256": str(npz["feature_table_sha256"].item()),
        "stages": stages,
    }


def save_cascade(cascade, path):
    """保存训练产出的级联模型

    输入：
        cascade: 训练好的级联模型。
        path: 输出文件路径。
    输出：
        无（写入磁盘）。
    说明：
        约定保存到 local/models/cascade.npz；保存前创建目标目录（若不存在）。
        保存 base_size、特征表版本/哈希、各层参数和阈值；
        与 detect.load_cascade 使用同一格式。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **_cascade_arrays(cascade))


def load_cascade(path):
    """加载级联模型（检测、评估阶段初始化用）。"""
    with np.load(path) as npz:
        return decode_cascade(npz)


# 二、断点续训状态


def save_checkpoint(
    cascade,
    previous_dr,
    previous_patch_fpr,
    previous_scan_fpr,
    path,
):
    """保存断点续训状态

    输入：
        cascade: 当前已通过验收的级联。
        previous_dr: 上一层累计检出率。
        previous_patch_fpr: 上一层 patch 负窗口误检率。
        previous_scan_fpr: 上一层整图扫描误检率，未知时传 None。
        path: 输出文件路径。
    说明：
        只保存级联和计算下一层目标所需的三个标量；hard negative 池不落盘，
        续训时在训练下一层之前用恢复的级联重新挖掘。
        键与 save_cascade 兼容，因此检查点文件本身也能被 load_cascade 当作模型加载。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = _cascade_arrays(cascade)
    arrays.update(
        {
            "checkpoint_version": np.int64(1),
            "previous_dr": np.float64(previous_dr),
            "previous_patch_fpr": np.float64(previous_patch_fpr),
            "previous_scan_fpr": np.float64(
                np.nan if previous_scan_fpr is None else previous_scan_fpr
            ),
        }
    )
    np.savez_compressed(path, **arrays)


def load_checkpoint(path):
    """加载断点续训状态

    输入：
        path: save_checkpoint 写出的检查点文件。
    输出：
        (cascade, previous_dr, previous_patch_fpr, previous_scan_fpr)；
        previous_scan_fpr 未知时为 None。
    """
    with np.load(path) as npz:
        cascade = decode_cascade(npz)
        previous_dr = float(npz["previous_dr"].item())
        previous_patch_fpr = float(npz["previous_patch_fpr"].item())
        scan_fpr = float(npz["previous_scan_fpr"].item())
    previous_scan_fpr = None if np.isnan(scan_fpr) else scan_fpr
    return cascade, previous_dr, previous_patch_fpr, previous_scan_fpr
