"""测评：训练侧逐窗口评估，测试侧每图评估，以及 ROC。

数据由 data 提供，检测由 detect 提供；本模块不依赖 train。
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import data, detect, feature

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"


# 一、内存结果数据结构


@dataclass
class MatchResult:
    """单图匹配结果。"""

    true_positive: int
    false_positive: int
    false_negative: int


@dataclass
class Evaluation:
    """逐窗口评估结果。"""

    detection_rate: float
    false_positive_rate_per_window: float
    false_positive_count: int
    windows_scanned: int


# 二、基础框匹配工具


def _iou_matrix(det_boxes, gt_boxes):
    """计算 M 个检测框与 K 个真值框两两之间的 IoU，返回形状 (M, K)。"""
    # 1. 提取 (x, y, w, h) 并转成左上/右下角点，广播到 (M, K)
    det = np.asarray([b[:4] for b in det_boxes], dtype=np.float64)
    gt = np.asarray([b[:4] for b in gt_boxes], dtype=np.float64)

    dx1, dy1 = det[:, 0:1], det[:, 1:2]
    dx2, dy2 = dx1 + det[:, 2:3], dy1 + det[:, 3:4]
    gx1, gy1 = gt[None, :, 0], gt[None, :, 1]
    gx2, gy2 = gx1 + gt[None, :, 2], gy1 + gt[None, :, 3]

    # 2. 交集面积除以并集面积得到 IoU 矩阵
    inter_w = np.maximum(0.0, np.minimum(dx2, gx2) - np.maximum(dx1, gx1))
    inter_h = np.maximum(0.0, np.minimum(dy2, gy2) - np.maximum(dy1, gy1))
    inter = inter_w * inter_h
    union = det[:, 2:3] * det[:, 3:4] + gt[None, :, 2] * gt[None, :, 3] - inter
    return inter / union


def match_image_detections(detections, ground_truth, iou_threshold):
    """把检测框与真值框按重叠比例匹配。

    输入：
        detections: 一张图上的检测框列表，每个为 (x, y, w, h, score)。
        ground_truth: 该图的真值框列表，每个为 (x, y, w, h)。
        iou_threshold: 判定匹配的重叠比例阈值。
    输出：
        MatchResult，包含 true_positive、false_positive、false_negative。
    """
    # 1. 无检测框或无真值框时直接得出结果
    num_det, num_gt = len(detections), len(ground_truth)
    if num_det == 0:
        return MatchResult(0, 0, num_gt)
    if num_gt == 0:
        return MatchResult(0, num_det, 0)

    # 2. 检测框按分数从高到低排序，并一次性计算 (M, K) 的 IoU 矩阵
    sorted_dets = sorted(detections, key=lambda b: float(b[4]), reverse=True)
    ious = _iou_matrix(sorted_dets, ground_truth)

    # 3. 贪心一对一匹配：高分框优先认领 IoU 最大且未被占用的真值框
    matched_gt = np.zeros(num_gt, dtype=bool)
    tp = 0
    fp = 0
    for row in ious:
        candidates = np.where(matched_gt, -1.0, row)
        best_gt = int(np.argmax(candidates))
        if candidates[best_gt] >= iou_threshold:
            matched_gt[best_gt] = True
            tp += 1
        else:
            fp += 1

    # 4. 未被认领的真值框计为漏检 FN
    fn = num_gt - tp
    return MatchResult(tp, fp, fn)


# 三、训练侧评估中测验证图（不做 NMS，供 train.py 调用）


def evaluate_cascade_per_window(cascade, dataset, detector_config):
    """训练侧评估：逐窗口统计检出率和误检率。

    输入：
        cascade: 级联模型。
        dataset: 验证集/无脸图集，含图像和真值。
        detector_config: 检测配置。
    输出：
        Evaluation：
        detection_rate 为检出率；
        false_positive_rate_per_window = false_positive_count / windows_scanned；
        windows_scanned 为所有图扫描的窗口总数。
    说明：
        对每张图调用 detect.scan_image（原始框，不做 NMS）得到带检测框的图，
        用于阈值校准、级联目标和 hard negative 筛选。
    """
    # 1. 初始化累计量与真值匹配 IoU 阈值
    match_iou = float(detector_config.get("match_iou_threshold", 0.5))
    total_tp = 0
    total_gt = 0
    total_fp = 0
    total_windows = 0

    # 2. 逐图执行原始滑窗扫描（不做 NMS），累计窗口数、检出人脸数和背景误检数
    for item in dataset:
        gt_boxes = item["boxes"]
        scan_result = detect.scan_image(item["image"], cascade, detector_config)
        total_windows += scan_result.windows_scanned

        # 2.1 无脸图：所有通过级联的窗口都是误检 FP
        if not gt_boxes:
            total_fp += len(scan_result.boxes)
            continue

        # 2.2 人脸图：一次算完 IoU 矩阵，按列算检出人脸数 TP，按行算背景误检数 FP
        total_gt += len(gt_boxes)
        if scan_result.boxes:
            ious = _iou_matrix(scan_result.boxes, gt_boxes)
            total_tp += int(np.sum(np.max(ious, axis=0) >= match_iou))
            total_fp += int(np.sum(np.max(ious, axis=1) < match_iou))

    # 3. 计算整体检出率与逐窗口误检率
    detection_rate = float(total_tp / total_gt) if total_gt else 1.0
    fpr = float(total_fp / total_windows) if total_windows else 0.0
    return Evaluation(
        detection_rate=detection_rate,
        false_positive_rate_per_window=fpr,
        false_positive_count=total_fp,
        windows_scanned=total_windows,
    )


# 四、测试侧评估与 ROC（含 NMS，训完模型后调用）


def evaluate_detector(cascade, dataset, detector_config):
    """测试侧评估：允许 NMS，返回每图检测结果。

    输入：
        cascade: 级联模型。
        dataset: 测试集，含图像和真值。
        detector_config: 检测配置，包含 iou_threshold。
    输出：
        (detection_rate, false_positive_count, detections_by_image)：
        detections_by_image 为按图分组的带分数检测框，供 ROC 使用。
    说明：
        对每张图调用 detect.detect_image（含 NMS），再用 match_image_detections 统计。
    """
    # 1. 初始化累计量与每图检测结果字典
    match_iou = float(detector_config.get("match_iou_threshold", 0.5))
    total_tp = 0
    total_gt = 0
    total_fp = 0
    detections_by_image = {}

    # 2. 逐图执行完整检测（含 NMS），并与真值框匹配统计 TP/FP
    for idx, item in enumerate(dataset):
        image_id = item.get("image_id", str(idx))
        gt_boxes = item["boxes"]

        dets = detect.detect_image(item["image"], cascade, detector_config)
        detections_by_image[image_id] = dets

        match = match_image_detections(dets, gt_boxes, match_iou)
        total_tp += match.true_positive
        total_fp += match.false_positive
        total_gt += len(gt_boxes)

    # 3. 返回整体检出率、总误检数以及供 ROC 使用的每图检测框
    detection_rate = float(total_tp / total_gt) if total_gt else 1.0
    return detection_rate, total_fp, detections_by_image


def compute_roc(detections_by_image, ground_truth_by_image,
                false_positive_counts, iou_threshold=0.5):
    """计算 ROC 曲线。

    输入：
        detections_by_image: 按图分组的带分数检测框。
        ground_truth_by_image: 按图分组的真值框。
        false_positive_counts: 需要报告的误检数序列。
        iou_threshold: 匹配 IoU 阈值。
    输出：
        ROC 数据，包含每个误检数下的检出率。
    说明：
        改变最终层分数阈值得到不同工作点，不使用训练集信息。
    """
    # 1. 收集所有图像 ID、真值框总数和从高到低排列的候选分数阈值
    image_ids = sorted(set(detections_by_image) | set(ground_truth_by_image))
    total_gt = sum(len(ground_truth_by_image.get(k, [])) for k in image_ids)
    scores = sorted(
        {float(b[4]) for dets in detections_by_image.values() for b in dets},
        reverse=True,
    )

    # 2. 扫描每个分数阈值，统计对应工作点的误检数 FP 与检出率 DR
    operating_points = []
    for threshold in [float("inf")] + scores:
        tp = 0
        fp = 0
        for img_id in image_ids:
            dets = [b for b in detections_by_image.get(img_id, []) if float(b[4]) >= threshold]
            match = match_image_detections(dets, ground_truth_by_image.get(img_id, []), iou_threshold)
            tp += match.true_positive
            fp += match.false_positive

        operating_points.append({
            "threshold": threshold,
            "false_positives": fp,
            "detection_rate": float(tp / total_gt) if total_gt else 1.0,
        })

    # 3. 对每个目标误检数上限，取满足 FP <= target_fp 时的最高检出率
    detection_rates = [
        max(
            (pt["detection_rate"] for pt in operating_points if pt["false_positives"] <= target_fp),
            default=0.0,
        )
        for target_fp in false_positive_counts
    ]

    return {
        "false_positive_counts": list(false_positive_counts),
        "detection_rates": detection_rates,
        "operating_points": operating_points,
    }


# 五、评估总入口


def evaluate_cbcl(cascade, split_dir, feature_table_path):
    """对每张 CBCL 测试图打一次级联分数，统计窗口级检出率和误报率。"""
    base_size = cascade["base_size"]
    positives, negatives = data.load_cbcl_patches(split_dir, base_size)
    feature_table = feature.load_feature_table(feature_table_path)

    def accepts(patch):
        integral, squared = feature.integral_images(patch)
        accepted, _ = detect.cascade_score(
            cascade,
            lambda ids: feature.normalized_feature_values(
                feature_table, ids, integral, squared, 0, 0, 1.0, base_size=base_size
            ),
        )
        return accepted

    true_positives = sum(map(accepts, positives))
    false_positives = sum(map(accepts, negatives))
    return Evaluation(true_positives / len(positives), false_positives / len(negatives),
                      false_positives, len(positives) + len(negatives))


def main(cbcl=False):
    """评估入口。

    输入：
        cbcl 为真时评估 CBCL 窗口，否则评估带框的整图数据。
    输出：
        无（保存指标和 ROC 数据）。
    说明：
        data.load_test_set 读取测试集，detect.load_cascade 加载模型，
        调用 evaluate_detector 和 compute_roc。
    """
    # 1. 从项目根目录的 config.json 读取模型、测试集和检测配置
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model_path = config["output_model"]
    detector_config = config["detector"]
    cascade = detect.load_cascade(model_path)
    if cbcl:
        result = evaluate_cbcl(cascade, config["evaluate"]["cbcl_test_dir"],
                               detector_config["feature_table_path"])
        print(f"CBCL 检出率: {result.detection_rate:.4f}, "
              f"误报率: {result.false_positive_rate_per_window:.4f}, "
              f"误报数: {result.false_positive_count}, 窗口数: {result.windows_scanned}")
        return

    test_config = config["test_data"]
    fp_targets = config["evaluate"]["false_positive_counts"]

    # 2. 加载测试集与模型，执行每图评估
    test_set = data.load_test_set(test_config)
    detection_rate, false_positive_count, detections_by_image = evaluate_detector(
        cascade, test_set, detector_config
    )

    # 3. 计算 ROC 曲线并输出指标
    ground_truth_by_image = {
        item.get("image_id", str(i)): item["boxes"] for i, item in enumerate(test_set)
    }
    roc = compute_roc(
        detections_by_image,
        ground_truth_by_image,
        fp_targets,
        iou_threshold=detector_config["match_iou_threshold"],
    )
    print(f"检出率: {detection_rate:.4f}, 误检数: {false_positive_count}")
    print(f"ROC ({roc['false_positive_counts']}): {roc['detection_rates']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估已训练的人脸级联模型")
    parser.add_argument("--cbcl", action="store_true", help="评估 CBCL 官方测试窗口")
    main(cbcl=parser.parse_args().cbcl)
