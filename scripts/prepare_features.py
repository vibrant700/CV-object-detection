"""特征表预处理脚本（自包含）。

枚举所有 Haar-like 特征的矩形角点，保存到与 src 同级的 cache 目录。
不导入 src.feature；不计算、不保存任何特征值。

输出格式与 src.feature.load_feature_table / load_feature_table_metadata 对应。
"""

import hashlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_SIZE = 24
OUTPUT_PATH = PROJECT_ROOT / "cache" / "feature_table.npz"
FORMAT_VERSION = "1"


def enumerate_features(base_size=24):
    """枚举所有 Haar-like 特征的矩形角点。

    输入：
        base_size: 基窗口边长，默认 24。
    输出：
        特征表（列表），每项为 {"rects": [...], "signs": [...]}；
        特征 ID 就是它在表中的下标。
    """
    base_size = int(base_size)
    feature_table = []

    # 2 矩形，水平：左右两个等宽矩形。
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

    # 2 矩形，垂直：上下两个等高矩形。
    for width in range(1, base_size + 1):
        for height in range(1, base_size // 2 + 1):
            feature_height = 2 * height
            for top in range(base_size - feature_height + 1):
                for left in range(base_size - width + 1):
                    feature_table.append(
                        {
                            "rects": [
                                (left, top, left + width, top + height),
                                (
                                    left,
                                    top + height,
                                    left + width,
                                    top + feature_height,
                                ),
                            ],
                            "signs": [1, -1],
                        }
                    )

    # 3 矩形，水平：中间为负区。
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
                                (
                                    left + 2 * width,
                                    top,
                                    left + feature_width,
                                    top + height,
                                ),
                            ],
                            "signs": [1, -1, 1],
                        }
                    )

    # 3 矩形，垂直：中间为负区。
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
                                (
                                    left,
                                    top + 2 * height,
                                    left + width,
                                    top + feature_height,
                                ),
                            ],
                            "signs": [1, -1, 1],
                        }
                    )

    # 4 矩形：2×2 棋盘，对角为正区。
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
                                (
                                    left,
                                    top + height,
                                    left + width,
                                    top + feature_height,
                                ),
                                (
                                    left + width,
                                    top + height,
                                    left + feature_width,
                                    top + feature_height,
                                ),
                            ],
                            "signs": [1, -1, -1, 1],
                        }
                    )

    return feature_table


def save_feature_table(feature_table, path, base_size=24):
    """保存特征表及其元数据。

    输入：
        feature_table: enumerate_features 返回的特征表。
        path: 输出文件路径。
        base_size: 基窗口边长，默认 24。
    输出：
        无（写入磁盘）。
    """
    offsets = np.zeros(len(feature_table) + 1, dtype=np.int64)
    rects = []
    signs = []
    for index, points in enumerate(feature_table):
        offsets[index + 1] = offsets[index] + len(points["rects"])
        rects.extend(points["rects"])
        signs.extend(points["signs"])

    rects_array = np.asarray(rects, dtype=np.int32).reshape(-1, 4)
    signs_array = np.asarray(signs, dtype=np.int8)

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
    """预处理入口。

    输入：
        base_size: 基窗口边长，默认 BASE_SIZE。
        output_path: 输出路径，默认 cache/feature_table.npz。
    输出：
        无（写入特征表）。
    """
    output_path = Path(output_path)
    feature_table = enumerate_features(base_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_feature_table(feature_table, str(output_path), base_size)


if __name__ == "__main__":
    main()
