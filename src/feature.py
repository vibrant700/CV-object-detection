"""特征表加载与特征求值。

特征表由 scripts/features/prepare_features.py 离线生成；本模块负责加载和运行时求值。

表项格式：
    {"rects": [(x1, y1, x2, y2), ...], "signs": [+1, -1, ...]}
    rect 为 24×24 基窗口下的半开区间坐标。

训练时 window_scale=1；检测时 window_scale = 窗口边长 / 24。
"""

import numpy as np


# 一、积分图计算


def integral_images(image):
    """计算原图与像素平方的积分图。

    阶段：训练时对每个 24×24 样本调用；检测时对图像金字塔每一层调用。
    对象：单张 H×W 灰度图。
    原理：通过二维前缀和预处理，使后续任意矩形区域像素和与窗口方差都在 O(1) 内算出；
          第 0 行和第 0 列补 0，矩形 [x1, x2) × [y1, y2) 的和为四角加减。
    输入：
        image: H×W 灰度图。
    输出：
        (integral, squared_integral)，均为 int64 的 (H+1)×(W+1) 数组。
    """
    # 1. 初始化 (H+1)×(W+1) 积分图缓冲，第 0 行/列为 0
    image = np.asarray(image)
    height, width = image.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    squared_integral = np.zeros((height + 1, width + 1), dtype=np.int64)

    # 2. 用 int64 沿行、列做二维累加，避免像素平方求和溢出
    image_int = image.astype(np.int64, copy=False)
    integral[1:, 1:] = np.cumsum(np.cumsum(image_int, axis=0), axis=1)
    squared_integral[1:, 1:] = np.cumsum(
        np.cumsum(image_int * image_int, axis=0), axis=1
    )
    return integral, squared_integral


# 二、特征表加载与紧凑表示


class FeatureTable(list):
    """只读特征表：对外兼容 list[dict]，内部附带定长紧凑数组供向量化批量查询。"""

    def __init__(self, offsets, rects, signs):
        # 1. 还原为标准 list[dict] 结构，保持按特征 ID 下标访问兼容
        super().__init__(
            {
                "rects": [tuple(map(int, rect)) for rect in rects[start:end]],
                "signs": signs[start:end].tolist(),
            }
            for start, end in zip(offsets[:-1], offsets[1:])
        )

        # 2. 打包为定长 (N, max_rects, 4) 与 (N, max_rects) 数组，空位 sign=0 不影响求和
        counts = np.diff(offsets)
        slots = np.arange(int(counts.max(initial=0)))
        valid = slots < counts[:, None]
        indices = (offsets[:-1, None] + slots)[valid]

        self._rects = np.zeros((*valid.shape, 4), dtype=np.int32)
        self._signs = np.zeros(valid.shape, dtype=np.int8)
        self._rects[valid] = rects[indices]
        self._signs[valid] = signs[indices]


def load_feature_table(path):
    """从磁盘加载离线生成的特征几何表。

    阶段：训练开始或检测首次扫描前调用一次。
    对象：cache/feature_table.npz。
    输入：
        path: 特征表文件路径。
    输出：
        FeatureTable 实例（兼容 list[dict]，支持批量向量化求值）。
    """
    with np.load(path) as data:
        return FeatureTable(data["offsets"], data["rects"], data["signs"])


def load_feature_table_metadata(path):
    """读取特征表的元信息。

    阶段：训练开始组装级联模型元数据时调用。
    对象：cache/feature_table.npz。
    输入：
        path: 特征表文件路径。
    输出：
        dict，包含 version、base_size、feature_count、sha256。
    """
    with np.load(path) as data:
        return {
            "version": str(data["version"].item()),
            "base_size": int(data["base_size"].item()),
            "feature_count": int(data["feature_count"].item()),
            "sha256": str(data["sha256"].item()),
        }


# 三、特征求值


def _rectangle_sum(integral, x1, y1, x2, y2):
    """利用积分图四角公式 O(1) 计算矩形 [x1, x2) × [y1, y2) 的像素和。"""
    return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]


def raw_feature_value(integral, feature_spec, window_x, window_y, window_scale=1.0):
    """计算单个 Haar 特征的原始值（未归一化）。

    阶段：单特征调试验证。
    对象：单个特征定义 {"rects": [...], "signs": [...]} 与积分图。
    原理：将特征内的 2~4 个矩形平移到窗口位置，用积分图求白区和减灰区和。
    输入：
        integral: 原图积分图。
        feature_spec: 单个特征的矩形角点与符号字典。
        window_x, window_y: 窗口左上角坐标。
        window_scale: 窗口相对基窗口的缩放因子。
    输出：
        原始特征值（整数）。
    """
    value = 0
    for (x1, y1, x2, y2), sign in zip(feature_spec["rects"], feature_spec["signs"]):
        value += sign * int(
            _rectangle_sum(
                integral,
                window_x + round(x1 * window_scale),
                window_y + round(y1 * window_scale),
                window_x + round(x2 * window_scale),
                window_y + round(y2 * window_scale),
            )
        )
    return value


def normalized_feature_values(feature_table, feature_ids, integral,
                              squared_integral, window_x, window_y,
                              window_scale, base_size=24):
    """批量计算当前窗口下指定特征的归一化值。

    阶段：训练构建特征矩阵（一次算几万个特征）；检测滑窗评估当前层（一次算几个特征）。
    对象：当前窗口（由 window_x, window_y, window_scale 定位）与目标特征 ID 列表。
    原理：先用原图与平方积分图 O(1) 算出窗口标准差 std（纯整数算方差分子防精度损失），
          再批量用高级索引算出所有矩形像素和并按正负号累加，最后除以 window_scale²·std
          消除光照对比度与尺度影响；零方差纯色窗口直接返回全零。
    输入：
        feature_table: FeatureTable 实例。
        feature_ids: 要计算的特征 ID 序列。
        integral, squared_integral: 原图与平方积分图。
        window_x, window_y: 窗口左上角坐标。
        window_scale: 窗口相对 base_size 的缩放因子。
        base_size: 基窗口边长，默认 24。
    输出：
        一维 float32 数组，长度等于 len(feature_ids)。
    """
    # 1. 用原图与平方积分图 O(1) 计算当前窗口的方差分子（area * Σx² - (Σx)²）
    ids = np.asarray(feature_ids, dtype=np.intp)
    side = round(base_size * window_scale)
    x2, y2 = window_x + side, window_y + side
    area = side * side

    total = int(_rectangle_sum(integral, window_x, window_y, x2, y2))
    total_sq = int(_rectangle_sum(squared_integral, window_x, window_y, x2, y2))
    variance_numerator = area * total_sq - total * total
    if variance_numerator <= 0:
        return np.zeros(ids.size, dtype=np.float32)

    # 2. 用 FeatureTable 紧凑数组批量向量化计算所有目标特征的原始值
    rects = np.rint(feature_table._rects[ids] * window_scale).astype(np.intp)
    left, top, right, bottom = np.moveaxis(rects, -1, 0)
    sums = _rectangle_sum(
        integral,
        left + window_x,
        top + window_y,
        right + window_x,
        bottom + window_y,
    )
    values = np.sum(sums * feature_table._signs[ids], axis=1)

    # 3. 除以 window_scale² · std 完成尺度与光照归一化
    std = np.sqrt(variance_numerator) / area
    return (values / (window_scale ** 2 * std)).astype(np.float32)


# 四、训练用批量特征求值


# 单块最多计算的特征数与元素预算（样本数 × 特征数 × 矩形数）
_BATCH_CHUNK_FEATURES = 256
_BATCH_MAX_ELEMENTS = 8_000_000


def normalized_feature_values_batch(feature_table, feature_ids, patches,
                                    base_size=24):
    """批量计算一批 base_size×base_size 窗口的归一化特征值。

    阶段：训练时为一批正/负样本构建特征矩阵。
    对象：形状 (样本数, base_size, base_size) 的灰度窗口栈。
    原理：把所有窗口放到批维度上构建积分图，再按特征分块向量化求矩形和；
          对每个窗口，结果与调用
          normalized_feature_values(ft, ids, ii, sq, 0, 0, 1.0, base_size)
          完全一致（整数运算逐位相同，最后同样除以 std 并转 float32），
          只是省去逐窗口调用与重复构造矩形坐标的开销。
    输入：
        feature_table: FeatureTable 实例。
        feature_ids: 要计算的特征 ID 序列。
        patches: (样本数, base_size, base_size) 的 uint8 灰度窗口。
        base_size: 基窗口边长，默认 24。
    输出：
        (样本数, len(feature_ids)) 的 float32 数组。
    """
    patches = np.asarray(patches)
    ids = np.asarray(feature_ids, dtype=np.intp)
    n_patches = patches.shape[0] if patches.ndim else 0
    if n_patches == 0:
        return np.zeros((0, ids.size), dtype=np.float32)
    if patches.ndim != 3 or patches.shape[1:] != (base_size, base_size):
        raise ValueError("patches 的形状必须为 (样本数, base_size, base_size)")

    side = base_size
    area = side * side

    # 1. 批量积分图：与 integral_images 的单图算法相同，第 0 行/列补 0
    image = patches.astype(np.int64)
    integral = np.zeros((n_patches, side + 1, side + 1), dtype=np.int64)
    integral[:, 1:, 1:] = np.cumsum(np.cumsum(image, axis=1), axis=2)
    squared_integral = np.zeros_like(integral)
    squared_integral[:, 1:, 1:] = np.cumsum(
        np.cumsum(image * image, axis=1), axis=2
    )

    # 2. 每个窗口的方差分子；零方差窗口整行输出 0
    total = integral[:, -1, -1]
    total_sq = squared_integral[:, -1, -1]
    variance_numerator = area * total_sq - total * total
    valid = variance_numerator > 0
    std = np.zeros(n_patches, dtype=np.float64)
    std[valid] = np.sqrt(variance_numerator[valid]) / area

    # 3. 预取本批特征对应的矩形坐标与符号（window_scale=1，与逐窗口实现一致）
    rects = np.rint(feature_table._rects[ids] * 1.0).astype(np.intp)
    signs = feature_table._signs[ids]
    stride = side + 1
    # 积分图转成 (像素位置, 样本) 的连续布局，按第一维 gather 比按第二维快
    flat = np.ascontiguousarray(
        integral.transpose(1, 2, 0).reshape(stride * stride, n_patches)
    )

    # 4. 按特征分块批量求矩形和，累加符号后除以 std
    max_rects = rects.shape[1]
    chunk = min(
        _BATCH_CHUNK_FEATURES,
        max(1, _BATCH_MAX_ELEMENTS // max(1, n_patches * max_rects)),
    )
    out = np.zeros((ids.size, n_patches), dtype=np.float32)
    for start in range(0, ids.size, chunk):
        end = min(start + chunk, ids.size)
        left, top, right, bottom = np.moveaxis(rects[start:end], -1, 0)
        sums = (
            flat[bottom * stride + right]
            - flat[top * stride + right]
            - flat[bottom * stride + left]
            + flat[top * stride + left]
        )
        values = np.sum(sums * signs[start:end, :, None], axis=1)
        block = np.zeros((end - start, n_patches), dtype=np.float64)
        np.divide(values, std[None, :], out=block, where=valid[None, :])
        out[start:end] = block.astype(np.float32)

    # 转回 (样本数, 特征数)；调用方用 np.vstack 时无需再复制
    return out.T
