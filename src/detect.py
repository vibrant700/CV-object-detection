"""预测代码：加载级联模型，做多尺度检测。

框表示：box = (x, y, w, h, score)，坐标均为原图坐标。
检测配置包含 scale_step、step_base_pixels、min_window_pixels、
max_window_pixels、feature_table_path 和 nms_iou_threshold。

特征由 feature 计算；图像由 data 加载。
这是系统中唯一的多尺度实现；训练验证和 negative 收集都调用它。
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import data, feature

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"

# 按路径缓存已加载的特征表，避免多图扫描时重复读盘
_FEATURE_TABLE_CACHE = {}


# 一、扫描结果数据结构


@dataclass
class ScanResult:
    """多尺度扫描结果。"""

    boxes: list
    windows_scanned: int


# 二、模型加载


def load_cascade(path):
    """加载级联模型。

    阶段：预测阶段或测试评估阶段的初始化。
    对象：磁盘上的模型文件 model/cascade.npz。
    原理：将 train.save_cascade 压缩保存的元数据与逐层 AdaBoost 弱分类器参数
          反序列化为内存中的 cascade 字典。
    """
    with np.load(path) as npz:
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


# 三、级联打分与多尺度滑窗扫描


def cascade_score(cascade, feature_evaluator):
    """按顺序执行级联并返回分数。

    输入：
        cascade: 级联模型。
        feature_evaluator: 回调，接收 feature_ids，返回归一化特征值数组。
    输出：
        (accepted, score)：
        accepted 为布尔值；score 为最后一层的加权投票分数。
        若在前面某层被拒绝，score 为 float("-inf")。
    说明：
        每层分数为 Σ alpha * h；
        接受条件为 score >= stage_threshold；
        回调由当前窗口的积分图和尺度提供，模型本身不感知尺度。
    """
    last_score = 0.0

    # 逐层评估：只算当前层需要的特征，不通过则立刻早停拒绝
    for stage in cascade["stages"]:
        values = np.asarray(feature_evaluator(stage["feature_ids"]), dtype=np.float32)

        # 弱分类器投票：polarity * value < polarity * threshold 输出 1，否则输出 0
        h = (
            stage["polarities"] * values < stage["polarities"] * stage["thresholds"]
        ).astype(np.float32)
        score = float(np.dot(stage["alphas"], h))

        if score < float(stage["stage_threshold"]):
            return False, float("-inf")
        last_score = score

    return True, last_score


_SCAN_BATCH_ELEMENTS = 250_000


def _prefetch_stage_arrays(cascade, feature_table):
    """把每层的特征 ID 展开成可直接批量求值的矩形坐标与符号。"""
    stage_arrays = []
    for stage in cascade["stages"]:
        ids = np.asarray(stage["feature_ids"], dtype=np.intp)
        stage_arrays.append(
            {
                "rects": feature_table._rects[ids].astype(np.int64),  # (F, R, 4)
                "signs": feature_table._signs[ids].astype(np.int64),  # (F, R)
                "polarities": stage["polarities"],
                "thresholds": stage["thresholds"],
                "alphas": stage["alphas"],
                "stage_threshold": float(stage["stage_threshold"]),
            }
        )
    return stage_arrays


def _scan_batch(
    stage_arrays,
    integral,
    squared_integral,
    window_x,
    window_y,
    scale,
    orig_win,
    base_size,
):
    """对一个窗口批次执行完整级联，返回通过全部层的框。
    输入：
        window_x, window_y: (N,) 窗口左上角坐标（金字塔图坐标）。
        scale: 该层缩放倍数，用于把窗口映射回原图。
    输出：
        原图坐标的 (x, y, w, h, score) 列表，顺序与逐窗口扫描一致。
    """
    # 1. 预取整批窗口坐标并初始化存活下标与分数缓冲
    alive = np.arange(window_x.size)
    scores = np.zeros(window_x.size, dtype=np.float32)
    stride = integral.shape[1]
    flat_integral = integral.reshape(-1)
    flat_squared = squared_integral.reshape(-1)
    area = base_size * base_size

    # 2. 逐层在该批的存活窗口上批量打分
    for stage in stage_arrays:
        if alive.size == 0:
            break
        xs = window_x[alive]
        ys = window_y[alive]

        # 2.1 用原图与平方积分图 O(1) 算整窗方差分子；零方差窗口特征值全 0
        hi_x, hi_y = xs + base_size, ys + base_size
        total = (
            flat_integral[hi_y * stride + hi_x]
            - flat_integral[ys * stride + hi_x]
            - flat_integral[hi_y * stride + xs]
            + flat_integral[ys * stride + xs]
        )
        total_sq = (
            flat_squared[hi_y * stride + hi_x]
            - flat_squared[ys * stride + hi_x]
            - flat_squared[hi_y * stride + xs]
            + flat_squared[ys * stride + xs]
        )
        variance_numerator = area * total_sq - total * total
        positive = variance_numerator > 0
        std = np.zeros(variance_numerator.shape, dtype=np.float64)
        std[positive] = np.sqrt(variance_numerator[positive]) / area

        # 2.2 逐个矩形批量求像素和，按符号累加成原始特征值（int64，逐位精确）
        rects = stage["rects"]
        signs = stage["signs"]
        values = np.zeros((alive.size, rects.shape[0]), dtype=np.int64)
        for r in range(rects.shape[1]):
            left = xs[:, None] + rects[:, r, 0][None, :]
            top = ys[:, None] + rects[:, r, 1][None, :]
            right = xs[:, None] + rects[:, r, 2][None, :]
            bottom = ys[:, None] + rects[:, r, 3][None, :]
            values += (
                flat_integral[bottom * stride + right]
                - flat_integral[top * stride + right]
                - flat_integral[bottom * stride + left]
                + flat_integral[top * stride + left]
            ) * signs[:, r][None, :]

        # 2.3 除以窗口标准差完成归一化（window_scale=1，与逐窗口实现一致）
        normalized = np.zeros(values.shape, dtype=np.float64)
        np.divide(values, std[:, None], out=normalized, where=positive[:, None])
        normalized = normalized.astype(np.float32)

        # 2.4 弱分类器投票并按层级阈值早停过滤
        polarities = stage["polarities"]
        h = (polarities * normalized < polarities * stage["thresholds"]).astype(
            np.float32
        )
        stage_scores = np.dot(h, stage["alphas"])
        scores[alive] = stage_scores
        alive = alive[stage_scores >= stage["stage_threshold"]]

    # 3. 把通过全部层的窗口映射回原图坐标，保持尺度内 y 优先的扫描顺序
    boxes = []
    for index in alive:
        x = int(window_x[index])
        y = int(window_y[index])
        boxes.append(
            (
                int(round(x * scale)),
                int(round(y * scale)),
                orig_win,
                orig_win,
                float(scores[index]),
            )
        )
    return boxes


def scan_image(image, cascade, config):
    """多尺度扫描（参考 OpenCV 图像金字塔实现），返回原始候选框和扫描窗口数。

    输入：
        image: 原始灰度图。
        cascade: 级联模型。
        config: 检测配置。
    输出：
        ScanResult：
        boxes 为原图坐标的 (x, y, w, h, score) 列表，未做 NMS；
        windows_scanned 为本次扫描评估的窗口总数。
    说明：
        参考 OpenCV CascadeClassifier::detectMultiScale：
        按 scale_step 逐层缩小图像，每层重建积分图并以固定 base_size×base_size
        窗口滑窗（window_scale=1.0），通过级联后再将框映射回原图坐标。
        每层的窗口按 chunk 批量向量化求值，代替逐窗口 Python 循环；
        输出框、分数与 windows_scanned 的语义与逐窗口实现一致。
    """
    # 1. 加载（并缓存）特征表
    ft_path = config["feature_table_path"]
    cache_key = str(Path(ft_path).resolve())
    if cache_key not in _FEATURE_TABLE_CACHE:
        _FEATURE_TABLE_CACHE[cache_key] = feature.load_feature_table(ft_path)
    feature_table = _FEATURE_TABLE_CACHE[cache_key]

    # 2. 解析尺度参数，生成等比递增的缩放倍数序列
    height, width = image.shape[:2]
    base_size = int(cascade["base_size"])
    scale_step = float(config.get("scale_step", 1.25))
    step = max(1, int(round(float(config.get("step_base_pixels", 2.0)))))
    min_window = int(config.get("min_window_pixels", base_size))
    max_side = min(
        height, width, int(config.get("max_window_pixels", min(height, width)))
    )

    scales = []
    scale = min_window / float(base_size)
    while int(round(base_size * scale)) <= max_side:
        scales.append(scale)
        scale *= scale_step

    # 3. 预取每层特征几何，并按特征规模确定每批窗口数（控制中间数组内存）
    stage_arrays = _prefetch_stage_arrays(cascade, feature_table)
    max_features = max(
        (int(np.asarray(stage["feature_ids"]).size) for stage in cascade["stages"]),
        default=1,
    )
    rect_slots = int(feature_table._rects.shape[1]) or 1
    chunk = max(
        256,
        min(4096, _SCAN_BATCH_ELEMENTS // max(1, max_features * rect_slots)),
    )

    # 4. 图像金字塔逐层扫描：缩图 -> 算积分图 -> 整层分块批量过级联 -> 映射回原图
    boxes = []
    windows_scanned = 0
    pil_src = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L")

    for s in scales:
        # 4.1 按当前尺度缩小图像并计算该层的积分图
        scaled_h = int(round(height / s))
        scaled_w = int(round(width / s))
        pyr_img = np.asarray(
            pil_src.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        integral, squared_integral = feature.integral_images(pyr_img)
        orig_win = int(round(base_size * s))

        # 4.2 枚举该层全部窗口位置（与 range 双层循环的数量、顺序一致）
        n_y = (scaled_h - base_size) // step + 1 if scaled_h >= base_size else 0
        n_x = (scaled_w - base_size) // step + 1 if scaled_w >= base_size else 0
        window_count = n_y * n_x
        windows_scanned += window_count
        if window_count == 0:
            continue

        # 4.3 按 chunk 生成窗口坐标并批量过级联，通过者映射回原图坐标
        for start in range(0, window_count, chunk):
            stop = min(start + chunk, window_count)
            positions = np.arange(start, stop, dtype=np.int64)
            window_y = (positions // n_x) * step
            window_x = (positions % n_x) * step
            boxes.extend(
                _scan_batch(
                    stage_arrays,
                    integral,
                    squared_integral,
                    window_x,
                    window_y,
                    s,
                    orig_win,
                    base_size,
                )
            )

    return ScanResult(boxes=boxes, windows_scanned=windows_scanned)


# 四、检测与非极大值抑制（NMS）


def detect_image(image, cascade, config):
    """面向用户的检测入口。

    输入：
        image: 原始灰度图。
        cascade: 级联模型。
        config: 检测配置，包含 iou_threshold。
    输出：
        合并后的最终框列表，每个为原图坐标的 (x, y, w, h, score)。
    说明：
        调用 scan_image 得到原始候选框，再按分数和 IoU 合并重叠框；
        训练验证应使用 scan_image 的原始框，不使用这里的 NMS 结果。
    """
    # 1. 多尺度扫描获取全部原始候选框
    boxes = scan_image(image, cascade, config).boxes
    if not boxes:
        return []

    # 2. 拆出所有框的角点坐标与面积，按分数从高到低排序
    iou_threshold = float(config.get("nms_iou_threshold", 0.3))
    arr = np.asarray(boxes, dtype=np.float64)
    x1, y1 = arr[:, 0], arr[:, 1]
    x2, y2 = x1 + arr[:, 2], y1 + arr[:, 3]
    areas = arr[:, 2] * arr[:, 3]
    order = np.argsort(-arr[:, 4])

    # 3. 贪心 NMS：每次保留当前最高分框，删除与其 IoU > iou_threshold 的重叠框
    keep = []
    while order.size > 0:
        idx = int(order[0])
        rest = order[1:]
        keep.append(boxes[idx])

        inter_w = np.maximum(
            0.0, np.minimum(x2[idx], x2[rest]) - np.maximum(x1[idx], x1[rest])
        )
        inter_h = np.maximum(
            0.0, np.minimum(y2[idx], y2[rest]) - np.maximum(y1[idx], y1[rest])
        )
        inter = inter_w * inter_h
        iou = inter / (areas[idx] + areas[rest] - inter)

        order = rest[iou <= iou_threshold]

    return keep


# 五、检测总入口


def main():
    """检测入口。

    输入：
        无函数参数；从配置读取模型路径、图片路径和检测配置。
    输出：
        无（把检测结果或可视化保存到磁盘/屏幕）。
    说明：
        预测需要模型 + 特征表；用 data.load_image 读取图片，
        load_cascade 加载模型，调用 detect_image 输出最终框。
    """
    # 1. 从项目根目录的 config.json 读取模型、图片和检测配置
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    paths_cfg = config["paths"]
    model_path = paths_cfg["output_model"]
    image_path = config["prediction"]["image_path"]
    detector_config = dict(config["detector"])
    detector_config.setdefault("feature_table_path", paths_cfg["feature_table"])

    # 2. 加载模型与灰度图，执行检测并输出最终框
    cascade = load_cascade(model_path)
    image = data.load_image(image_path)
    boxes = detect_image(image, cascade, detector_config)
    print(f"检测到 {len(boxes)} 个人脸框：{boxes}")
