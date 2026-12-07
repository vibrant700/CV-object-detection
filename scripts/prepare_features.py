"""特征表预处理脚本（自包含）。

离线枚举基窗口内全部 Haar-like 特征的矩形角点与符号，保存到 local/cache/feature_table.npz。
不导入 src.feature；只保存几何定义与元数据，不计算也不保存任何图像特征值。
"""

import hashlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_SIZE = 24
OUTPUT_PATH = PROJECT_ROOT / "local" / "cache" / "feature_table.npz"
FORMAT_VERSION = "1"


# 一、枚举 Haar 特征几何


def enumerate_features(base_size=24):
    """枚举基窗口内全部 5 类 Haar-like 特征的矩形角点。

    阶段：训练前的离线预处理（仅运行一次）。
    对象：base_size × base_size 基窗口（24×24 共 162,336 个特征）。
    原理：依次遍历水平 2 矩形、垂直 2 矩形、水平 3 矩形、垂直 3 矩形与 2×2 棋盘
          4 矩形的所有合法尺寸与平移位置；列表下标即全局特征 ID。
    输入：
        base_size: 基窗口边长，默认 24。
    输出：
        特征列表，每项为 {"rects": [(x1, y1, x2, y2), ...], "signs": [+1, -1, ...]}。
    """
    base_size = int(base_size)
    feature_table = []

    # 1. 2 矩形（水平）：左右两个等宽矩形
    for width in range(1, base_size // 2 + 1):
        feature_width = 2 * width
        for height in range(1, base_size + 1):
            for top in range(base_size - height + 1):
                for left in range(base_size - feature_width + 1):
                    feature_table.append(
                        {
                            "rects": [
                                (left, top, left + width, top + height),
                                (left + width, top, left + feature_width, top + height),
                            ],
                            "signs": [1, -1],
                        }
                    )

    # 2. 2 矩形（垂直）：上下两个等高矩形
    for width in range(1, base_size + 1):
        for height in range(1, base_size // 2 + 1):
            feature_height = 2 * height
            for top in range(base_size - feature_height + 1):
                for left in range(base_size - width + 1):
                    feature_table.append(
                        {
                            "rects": [
                                (left, top, left + width, top + height),
                                (left, top + height, left + width, top + feature_height),
                            ],
                            "signs": [1, -1],
                        }
                    )

    # 3. 3 矩形（水平）：中间为负区
    for width in range(1, base_size // 3 + 1):
        feature_width = 3 * width
        for height in range(1, base_size + 1):
            for top in range(base_size - height + 1):
                for left in range(base_size - feature_width + 1):
                    feature_table.append(
                        {
                            "rects": [
                                (left, top, left + width, top + height),
                                (left + width, top, left + 2 * width, top + height),
                                (left + 2 * width, top, left + feature_width, top + height),
                            ],
                            "signs": [1, -1, 1],
                        }
                    )

    # 4. 3 矩形（垂直）：中间为负区
    for width in range(1, base_size + 1):
        for height in range(1, base_size // 3 + 1):
            feature_height = 3 * height
            for top in range(base_size - feature_height + 1):
                for left in range(base_size - width + 1):
                    feature_table.append(
                        {
                            "rects": [
                                (left, top, left + width, top + height),
                                (left, top + height, left + width, top + 2 * height),
                                (left, top + 2 * height, left + width, top + feature_height),
                            ],
                            "signs": [1, -1, 1],
                        }
                    )

    # 5. 4 矩形（2×2 棋盘）：对角为正区
    for width in range(1, base_size // 2 + 1):
        feature_width = 2 * width
        for height in range(1, base_size // 2 + 1):
            feature_height = 2 * height
            for top in range(base_size - feature_height + 1):
                for left in range(base_size - feature_width + 1):
                    feature_table.append(
                        {
                            "rects": [
                                (left, top, left + width, top + height),
                                (left + width, top, left + feature_width, top + height),
                                (left, top + height, left + width, top + feature_height),
                                (left + width, top + height, left + feature_width, top + feature_height),
                            ],
                            "signs": [1, -1, -1, 1],
                        }
                    )

    return feature_table


# 二、压缩保存与脚本入口


def save_feature_table(feature_table, path, base_size=24):
    """将特征表打包为扁平数组并附带 sha256 元数据写入 .npz。

    阶段：特征枚举完成后立即调用。
    对象：enumerate_features 返回的特征列表。
    原理：将变长（2~4 个矩形）特征展平为 offsets + rects + signs 三个紧凑数组保存，
          并计算 sha256 与版本元信息供加载端识别。
    输入：
        feature_table: 特征表列表。
        path: 输出 .npz 路径。
        base_size: 基窗口边长。
    输出：
        无（写入磁盘）。
    """
    # 1. 将变长特征展平为 offsets、rects、signs 三个紧凑数组
    offsets = np.zeros(len(feature_table) + 1, dtype=np.int64)
    rects = []
    signs = []
    for index, feature_spec in enumerate(feature_table):
        offsets[index + 1] = offsets[index] + len(feature_spec["rects"])
        rects.extend(feature_spec["rects"])
        signs.extend(feature_spec["signs"])

    rects_array = np.asarray(rects, dtype=np.int32).reshape(-1, 4)
    signs_array = np.asarray(signs, dtype=np.int8)

    # 2. 计算内容 sha256 并压缩保存为 .npz
    digest = hashlib.sha256()
    digest.update(offsets.tobytes())
    digest.update(rects_array.tobytes())
    digest.update(signs_array.tobytes())

    np.savez_compressed(
        path,
        offsets=offsets,
        rects=rects_array,
        signs=signs_array,
        base_size=np.int32(base_size),
        feature_count=np.int64(len(feature_table)),
        version=np.array(FORMAT_VERSION),
        sha256=np.array(digest.hexdigest()),
    )


def main(base_size=BASE_SIZE, output_path=OUTPUT_PATH):
    """离线特征表生成入口。"""
    output_path = Path(output_path)
    feature_table = enumerate_features(base_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_feature_table(feature_table, str(output_path), base_size)


if __name__ == "__main__":
    main()
