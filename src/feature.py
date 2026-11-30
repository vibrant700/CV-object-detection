"""特征表加载与特征求值。

特征表由 scripts/features/prepare_features.py 离线生成；本模块负责加载和运行时求值。

表项格式：
    {"rects": [(x1, y1, x2, y2), ...], "signs": [+1, -1, ...]}
    rect 为 24×24 基窗口下的半开区间坐标。

训练时 window_scale=1；检测时 window_scale = 窗口边长 / 24。
"""

import numpy as np


def integral_images(image):
    """计算原图和像素平方的积分图。

    约定：
        integral 形状为 (H+1, W+1)，第 0 行/列为 0；
        integral[y, x] = image[:y, :x] 的像素和；
        矩形 [x1, x2) × [y1, y2) 的和为
        integral[y2, x2] - integral[y1, x2]
        - integral[y2, x1] + integral[y1, x1]。

    输入：
        image: H×W 灰度图。
    输出：
        (integral, squared_integral)，均为 int64 的 (H+1)×(W+1) 数组。
    """
    image = np.asarray(image)
    height, width = image.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    squared_integral = np.zeros((height + 1, width + 1), dtype=np.int64)

    image_int = image.astype(np.int64, copy=False)
    integral[1:, 1:] = np.cumsum(np.cumsum(image_int, axis=0), axis=1)
    squared_integral[1:, 1:] = np.cumsum(
        np.cumsum(image_int * image_int, axis=0), axis=1
    )
    return integral, squared_integral


class FeatureTable(list):
    """由磁盘加载的只读特征定义，附带用于批量查询的定长矩形坐标。"""

    def __init__(self, offsets, rects, signs):
        super().__init__({
            "rects": [tuple(map(int, rect)) for rect in rects[start:end]],
            "signs": signs[start:end].tolist(),
        } for start, end in zip(offsets[:-1], offsets[1:]))
        counts = np.diff(offsets)
        slots = np.arange(int(counts.max(initial=0)))
        valid = slots < counts[:, None]
        indices = (offsets[:-1, None] + slots)[valid]
        self._rects = np.zeros((*valid.shape, 4), dtype=np.int32)
        self._signs = np.zeros(valid.shape, dtype=np.int8)
        self._rects[valid] = rects[indices]
        self._signs[valid] = signs[indices]


def load_feature_table(path):
    """加载特征表。

    输入：
        path: prepare_features.py 生成的特征表文件路径。
    输出：
        特征表，结构与脚本内 enumerate_features 的返回值一致。
    """
    with np.load(path) as data:
        offsets = data["offsets"]
        rects = data["rects"]
        signs = data["signs"]

    return FeatureTable(offsets, rects, signs)


def load_feature_table_metadata(path):
    """加载特征表元数据。

    输入：
        path: 特征表文件路径。
    输出：
        dict，包含 version、base_size、feature_count、sha256；
        旧文件缺少元数据时，对应值为 "0"/None。
    """
    with np.load(path) as data:
        files = set(data.files)
        return {
            "version": str(data["version"].item()) if "version" in files else "0",
            "base_size": int(data["base_size"].item()) if "base_size" in files else None,
            "feature_count": int(data["feature_count"].item()) if "feature_count" in files else None,
            "sha256": str(data["sha256"].item()) if "sha256" in files else None,
        }


def _rectangle_sum(integral, x1, y1, x2, y2):
    return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]


def raw_feature_value(integral, feature_table, window_x, window_y,
                      window_scale=1.0):
    """计算单个特征的原始值。

    输入：
        integral: 积分图。
        feature_table: 单个特征的矩形角点，即 {"rects": [...], "signs": [...]}。
        window_x: 窗口左上角的横坐标。
        window_y: 窗口左上角的纵坐标。
        window_scale: 窗口相对 24×24 的缩放因子。
    输出：
        白区像素和减灰区像素和得到的原始特征值（未归一化）。
    """
    value = 0
    for (x1, y1, x2, y2), sign in zip(feature_table["rects"], feature_table["signs"]):
        value += sign * int(_rectangle_sum(
            integral,
            window_x + round(x1 * window_scale), window_y + round(y1 * window_scale),
            window_x + round(x2 * window_scale), window_y + round(y2 * window_scale),
        ))
    return value


def normalized_feature_values(feature_table, feature_ids, integral,
                              squared_integral, window_x, window_y,
                              window_scale, base_size=24):
    """计算指定特征的归一化值。

    输入：
        feature_table: 特征表。
        feature_ids: 要计算的特征 ID 序列。
        integral: 积分图。
        squared_integral: 平方积分图。
        window_x: 窗口左上角的横坐标。
        window_y: 窗口左上角的纵坐标。
        window_scale: 窗口相对 24×24 的缩放因子。
    输出：
        一维数组，长度等于 len(feature_ids)，
        每个值为原始值 / (window_scale²·std)。零方差窗口返回全零。

    说明：
        训练时传入 24×24 patch 的积分图，窗口坐标为 0，
        window_scale=1，feature_ids=训练子集；
        检测时传入整图积分图，窗口坐标和 window_scale 对应当前窗口。
    """
    if window_scale <= 0:
        raise ValueError("window_scale 必须大于零")
    side = round(base_size * window_scale)
    x2, y2 = window_x + side, window_y + side
    if (side < 1 or window_x < 0 or window_y < 0
            or y2 >= integral.shape[0] or x2 >= integral.shape[1]):
        raise ValueError("特征窗口超出图像范围")

    ids = np.asarray(feature_ids, dtype=np.intp)
    area = side * side
    total = int(_rectangle_sum(integral, window_x, window_y, x2, y2))
    total_sq = int(_rectangle_sum(squared_integral, window_x, window_y, x2, y2))
    variance_numerator = area * total_sq - total * total
    if variance_numerator <= 0 or ids.size == 0:
        return np.zeros(ids.size, dtype=np.float32)

    if isinstance(feature_table, FeatureTable):
        rects = feature_table._rects[ids]
        if window_scale != 1.0:
            rects = np.rint(rects * window_scale).astype(np.intp)
        left, top, right, bottom = np.moveaxis(rects, -1, 0)
        sums = _rectangle_sum(integral, left + window_x, top + window_y,
                              right + window_x, bottom + window_y)
        values = np.sum(sums * feature_table._signs[ids], axis=1)
    else:
        values = np.array([
            raw_feature_value(integral, feature_table[i], window_x, window_y, window_scale)
            for i in ids
        ])
    std = np.sqrt(variance_numerator) / area
    return (values / (window_scale ** 2 * std)).astype(np.float32)
