"""训练代码：主训练循环放在 main 中。

训练样本由 data 提供；特征由 feature 按需计算；
验证和 hard negative 扫描调用 detect/evaluate。
训练核心保持单尺度，尺度只出现在检测验证和负样本收集中。

main 是训练编排；其余函数为接口占位。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import data, detect, evaluate, feature, model_io, progress


_GPU_BACKEND = None
# 最近一次训练的非异常停止原因，供日志脚本读取
STOP_REASON = None


def _log(message):
    progress.log(message)


def _gpu_backend():
    """返回可用的 GPU 后端模块；没有 torch 或 CUDA 时返回 None。"""
    global _GPU_BACKEND
    if _GPU_BACKEND is None:
        try:
            from . import gpu_backend
        except ImportError:
            _GPU_BACKEND = False
        else:
            _GPU_BACKEND = gpu_backend if gpu_backend.is_available() else False
    return _GPU_BACKEND or None


def train_stage(feature_matrix, labels, weak_classifier_count, feature_ids):
    """训练单层 AdaBoost

    输入：
        feature_matrix: 形状为 (样本数, 参与训练的特征数) 的特征值矩阵。
        labels: 样本标签，1 为人脸，0 为非人脸。
        weak_classifier_count: 该层使用的弱分类器数量。
        feature_ids: 与矩阵列一一对应的全局特征 ID。
    输出：
        stage 结构，包含全局 feature_ids、polarities、thresholds、alphas、
        stage_threshold。
    说明：
        有可用 CUDA 时在 GPU 上执行特征扫描，否则回退到 numpy 实现；
        两种实现的输入、输出与算法完全一致。
    """
    backend = _gpu_backend()
    if backend is not None:
        return backend.train_stage(
            feature_matrix, labels, weak_classifier_count, feature_ids
        )
    return _train_stage_numpy(
        feature_matrix, labels, weak_classifier_count, feature_ids
    )


def _train_stage_numpy(feature_matrix, labels, weak_classifier_count, feature_ids):
    """numpy 参考实现：语义与公开的 train_stage 完全一致。"""
    feature_matrix = np.asarray(feature_matrix, dtype=np.float32)
    labels = np.asarray(labels)
    feature_ids = np.asarray(feature_ids, dtype=np.int64)

    n_samples, n_features = feature_matrix.shape
    if len(feature_ids) != n_features:
        raise ValueError("feature_ids 的长度必须等于特征矩阵的列数")
    if weak_classifier_count < 1:
        raise ValueError("weak_classifier_count 必须为正数")

    positive = labels == 1
    n_positives = int(positive.sum())
    n_negatives = n_samples - n_positives
    if n_positives == 0 or n_negatives == 0:
        raise ValueError("正负样本都必须非空")

    # 每块的元素数控制在一百万左右，避免一次物化 N×F 的中间数组
    chunk_size = max(1, 1000000 // max(1, n_samples))

    # 1. 每个特征只排序一次，M 轮弱分类器复用排序结果
    order = np.empty((n_samples, n_features), dtype=np.int32)
    for start in range(0, n_features, chunk_size):
        end = min(start + chunk_size, n_features)
        order[:, start:end] = np.argsort(feature_matrix[:, start:end], axis=0)

    # 2. 初始权重：正负样本各占总权重的一半
    weights = np.where(positive, 0.5 / n_positives, 0.5 / n_negatives)

    selected_columns = []
    polarities = []
    thresholds = []
    alphas = []

    # 3. 逐轮学习一个弱分类器
    for _ in range(weak_classifier_count):
        weights /= weights.sum()

        best_error = np.inf
        best_column = -1
        best_polarity = 0
        best_threshold = 0.0

        # 3.1 分块扫描所有特征，避免一次物化 N×F 的中间数组
        for start in range(0, n_features, chunk_size):
            end = min(start + chunk_size, n_features)
            width = end - start
            local = np.arange(width)

            ord_c = order[:, start:end]
            values = np.take_along_axis(feature_matrix[:, start:end], ord_c, axis=0)
            sorted_weights = weights[ord_c]
            sorted_positive = positive[ord_c]

            # 3.2 排序后的加权前缀和
            cumulative_positive = np.cumsum(sorted_weights * sorted_positive, axis=0)
            cumulative_negative = np.cumsum(sorted_weights * ~sorted_positive, axis=0)
            total_positive = cumulative_positive[-1]
            total_negative = cumulative_negative[-1]

            zeros = np.zeros((1, width))
            cumulative_positive = np.vstack([zeros, cumulative_positive])
            cumulative_negative = np.vstack([zeros, cumulative_negative])

            # 3.3 两种极性的加权错误
            #     +1：左侧判正、右侧判负  → 左负 + 右正
            #     -1：左侧判负、右侧判正  → 左正 + 右负
            error_positive = cumulative_negative[:-1] + (
                total_positive - cumulative_positive[:-1]
            )
            error_negative = cumulative_positive[:-1] + (
                total_negative - cumulative_negative[:-1]
            )

            # 3.4 只保留 v[k] < v[k+1] 的切分点。
            #     polarity=+1 用上界 v[k+1] 作阈值，
            #     polarity=-1 用下界 v[k] 作阈值，
            #     避免 float32 中点舍入后落回端点导致严格不等式失效。
            valid = np.vstack(
                [
                    np.ones((1, width), dtype=bool),
                    values[:-1] < values[1:],
                ]
            )
            threshold_positive = np.vstack(
                [
                    np.full((1, width), -np.inf, dtype=np.float32),
                    values[1:],
                ]
            )
            threshold_negative = np.vstack(
                [
                    np.full((1, width), -np.inf, dtype=np.float32),
                    values[:-1],
                ]
            )

            error_positive = np.where(valid, error_positive, np.inf)
            error_negative = np.where(valid, error_negative, np.inf)

            rows_positive = np.argmin(error_positive, axis=0)
            rows_negative = np.argmin(error_negative, axis=0)
            errors_positive = error_positive[rows_positive, local]
            errors_negative = error_negative[rows_negative, local]

            choose_positive = errors_positive <= errors_negative
            chunk_errors = np.where(choose_positive, errors_positive, errors_negative)
            chunk_polarities = np.where(choose_positive, 1, -1)
            chunk_thresholds = np.where(
                choose_positive,
                threshold_positive[rows_positive, local],
                threshold_negative[rows_negative, local],
            )

            j = int(np.argmin(chunk_errors))
            if chunk_errors[j] < best_error:
                best_error = float(chunk_errors[j])
                best_column = start + j
                best_polarity = int(chunk_polarities[j])
                best_threshold = float(chunk_thresholds[j])

        # 3.5 由加权错误计算投票权重 alpha
        error = float(np.clip(best_error, 1e-12, 1.0 - 1e-12))
        alpha = 0.5 * float(np.log((1.0 - error) / error))

        selected_columns.append(best_column)
        polarities.append(best_polarity)
        thresholds.append(best_threshold)
        alphas.append(alpha)

        # 3.6 更新样本权重：分错的样本权重变大
        values = feature_matrix[:, best_column]
        predictions = best_polarity * values < best_polarity * best_threshold
        signed_labels = np.where(positive, 1.0, -1.0)
        weights *= np.exp(-alpha * signed_labels * (2.0 * predictions - 1.0))

    selected_columns = np.asarray(selected_columns, dtype=np.int64)
    alphas = np.asarray(alphas, dtype=np.float32)

    return {
        "feature_ids": feature_ids[selected_columns],
        "polarities": np.asarray(polarities, dtype=np.int8),
        "thresholds": np.asarray(thresholds, dtype=np.float32),
        "alphas": alphas,
        "stage_threshold": float(0.5 * np.sum(alphas)),
    }


def collect_hard_negatives(
    cascade,
    nonface_paths,
    detector_config,
    hard_negative_batch_limit,
    per_image_limit,
    rng,
):
    """收集当前级联的 hard negatives

    输入：
        cascade: 当前级联模型。
        nonface_paths: 无脸原图路径列表。
        detector_config: 检测配置，包含 feature_table_path、scale_step、step_base_pixels 等。
        hard_negative_batch_limit: 最多收集的负样本数量。
        per_image_limit: 每张无脸图最多贡献的负样本数量。
        rng: 随机数生成器，用于每轮打乱无脸图扫描顺序。
    输出：
        负样本 patch 列表，每个为 24×24；数量不超过 hard_negative_batch_limit。
    说明：
        每轮按 rng 打乱路径后逐张读图并调用 detect.scan_image，
        使用返回的原始框（不做 NMS），窗口可能是 24×window_scale，
        裁剪后 resize 到 24×24。每张图最多取 per_image_limit 个，
        保证负样本分散在多张图上，避免只来自少数几张图造成过拟合。
    """
    base_size = int(cascade["base_size"])
    patches = []
    seen = set()
    for index in rng.permutation(len(nonface_paths)):
        image = data.load_image(nonface_paths[index])
        scan = detect.scan_image(image, cascade, detector_config)
        collected = 0
        for x, y, w, h, _ in scan.boxes:
            # 对范围做保证,不满足的直接舍弃
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2 = min(image.shape[1], int(x + w))
            y2 = min(image.shape[0], int(y + h))
            if x2 <= x1 or y2 <= y1:
                continue
            # 裁剪图像
            patch = data.crop_resize(image, (x1, y1, x2 - x1, y2 - y1), base_size)
            # 进行去重
            key = patch.tobytes()
            if key in seen:
                continue
            seen.add(key)
            patches.append(patch)
            collected += 1
            # 若达到总上限则提前停止；否则达到本图上限后换下一张
            if len(patches) >= hard_negative_batch_limit:
                return patches
            if collected >= per_image_limit:
                break
    return patches


@dataclass(frozen=True)
class _StageGateConfig:
    """单层训练与验收的固定参数（来自 training 配置）。"""

    init_weak: int
    max_weak: int
    weak_step: int
    stage_dr_target: float
    stage_fpr_target: float
    patch_gate_min_events: int
    target_fpr: float
    confidence: float
    seed: int


@dataclass
class _StageOutcome:
    """单层训练与验收的结果。"""

    accepted: bool
    stage_index: int
    dr: float
    patch_fpr: float
    current: evaluate.Evaluation
    scan: Optional[evaluate.Evaluation]
    scan_upper: Optional[float]


def _train_one_stage(
    cascade,
    feature_matrix,
    labels,
    training_feature_ids,
    calibrate_stage,
    scan_validation_set,
    detector_config,
    stage_config,
    previous_dr,
    previous_patch_fpr,
    previous_scan_fpr,
):
    """训练一层，并按 patch/整图扫描判据迭代弱分类器数量。

    输入：
        cascade: 当前级联；候选层会先追加，重试时弹出。
        feature_matrix: 当前层“正样本 + 负样本”的特征矩阵。
        labels: 与 feature_matrix 行对应的标签。
        training_feature_ids: 参与训练的特征全局 ID。
        calibrate_stage: 阈值校准回调 (stage, target_dr) → 评估结果。
        scan_validation_set: 整图扫描验证集；为空时只用 patch 判据。
        detector_config: 检测配置（尺度、步长、特征表路径等）。
        stage_config: 本层的判据目标和弱分类器数量参数。
        previous_dr, previous_patch_fpr, previous_scan_fpr: 上一层指标。
    输出：
        _StageOutcome。accepted=False 表示扫描判据加满弱分类器仍不达标，
        此时候选层保留在 cascade["stages"] 中，由调用方决定停止；
        patch 判据加满仍不达标时抛出 RuntimeError（与原逻辑一致）。
    """
    init_weak = stage_config.init_weak
    max_weak = stage_config.max_weak
    weak_step = stage_config.weak_step
    stage_dr_target = stage_config.stage_dr_target
    stage_fpr_target = stage_config.stage_fpr_target
    patch_gate_min_events = stage_config.patch_gate_min_events
    target_fpr = stage_config.target_fpr
    confidence = stage_config.confidence
    seed = stage_config.seed

    weak_count = init_weak
    candidate_scan = None
    candidate_scan_upper = None
    while True:
        stage_index = len(cascade["stages"]) + 1
        dr_target = stage_dr_target * previous_dr
        patch_target = stage_fpr_target * previous_patch_fpr
        scan_target = (
            stage_fpr_target * previous_scan_fpr
            if previous_scan_fpr is not None
            else None
        )
        target_text = (
            f"targets dr>={dr_target:.6f} "
            f"patch_fpr<={patch_target:.6g}"
        )
        if scan_target is not None:
            target_text += f" scan_fpr<={scan_target:.6g}"
        target_text += f" stop<={target_fpr:.6g}"
        _log(
            f"stage={stage_index} weak={weak_count} train_start "
            f"{target_text}"
        )
        stage = train_stage(
            feature_matrix, labels, weak_count, training_feature_ids
        )
        cascade["stages"].append(stage)
        current = calibrate_stage(stage, dr_target)
        dr = current.detection_rate
        patch_fpr = current.false_positive_rate_per_negative_window
        candidate_scan = None
        candidate_scan_upper = None
        _log(
            f"stage={stage_index} weak={weak_count} train_end "
            f"dr={dr:.6f}/{dr_target:.6f} "
            f"neg_fp={current.negative_false_positive_count} "
            f"neg_windows={current.negative_windows_scanned} "
            f"neg_fpr={patch_fpr:.6g} "
            f"threshold={float(stage['stage_threshold']):.6g}"
        )

        previous_patch_events = (
            previous_patch_fpr * current.negative_windows_scanned
        )
        use_patch_gate = (
            previous_patch_events >= patch_gate_min_events
            or not scan_validation_set
            or previous_scan_fpr is None
        )
        if use_patch_gate:
            gate_target = patch_target
            gate_ok = patch_fpr <= gate_target
            dr_ok = dr >= dr_target
            if gate_ok and dr_ok:
                _log(
                    f"stage={stage_index} weak={weak_count} "
                    f"decision=accept gate=patch "
                    f"neg_fpr_target={gate_target:.6g}"
                )
                return _StageOutcome(
                    True, stage_index, dr, patch_fpr, current, None, None
                )
            next_weak = min(weak_count + weak_step, max_weak)
            if weak_count >= max_weak:
                _log(
                    f"stage={stage_index} weak={weak_count} "
                    f"decision=fail gate=patch "
                    f"reason=max_weak_classifiers"
                )
                raise RuntimeError(
                    "当前层无法同时达到误检率和检出率目标"
                )
            _log(
                f"stage={stage_index} weak={weak_count} "
                f"decision=retry gate=patch "
                f"neg_fpr_target={gate_target:.6g} "
                f"next_weak={next_weak}"
            )
            cascade["stages"].pop()
            weak_count = next_weak
            continue

        _log(
            f"stage={stage_index} weak={weak_count} "
            f"scan_start images={len(scan_validation_set)} "
            f"reason=gate"
        )
        candidate_scan = evaluate.evaluate_cascade_on_images(
            cascade, scan_validation_set, detector_config
        )
        candidate_scan_upper = (
            evaluate.false_positive_rate_upper_bound(
                candidate_scan, confidence=confidence, seed=seed
            )
        )
        _log(
            f"stage={stage_index} scan_end "
            f"scan_fp={candidate_scan.false_positive_count} "
            f"scan_windows={candidate_scan.windows_scanned} "
            f"scan_fpr={candidate_scan.false_positive_rate_per_window:.6g} "
            f"scan_fpr_upper={candidate_scan_upper:.6g} "
            f"target={target_fpr:.6g}"
        )
        # use_patch_gate 为 False 时上一层已有扫描结果，scan_target 必存在；
        # 万一状态异常则退回 patch 目标，保证不会因此中断训练。
        gate_target = (
            scan_target if scan_target is not None else patch_target
        )
        gate_ok = (
            candidate_scan.false_positive_rate_per_window
            <= gate_target
        )
        dr_ok = dr >= dr_target
        if gate_ok and dr_ok:
            _log(
                f"stage={stage_index} weak={weak_count} "
                f"decision=accept gate=scan "
                f"scan_fpr_target={gate_target:.6g}"
            )
            return _StageOutcome(
                True,
                stage_index,
                dr,
                patch_fpr,
                current,
                candidate_scan,
                candidate_scan_upper,
            )
        next_weak = min(weak_count + weak_step, max_weak)
        if weak_count >= max_weak:
            # 已进入整图扫描判据阶段：即使本层达不到减半目标，
            # 也保留当前这一层并停止训练，最后照常保存模型，
            # 而不抛异常丢弃前面已经训练好的所有层。
            _log(
                f"stage={stage_index} weak={weak_count} "
                f"decision=fail gate=scan "
                f"reason=max_weak_classifiers "
                f"scan_fpr="
                f"{candidate_scan.false_positive_rate_per_window:.6g} "
                f"scan_fpr_upper={candidate_scan_upper:.6g}"
            )
            return _StageOutcome(
                False,
                stage_index,
                dr,
                patch_fpr,
                current,
                candidate_scan,
                candidate_scan_upper,
            )
        _log(
            f"stage={stage_index} weak={weak_count} "
            f"decision=retry gate=scan "
            f"scan_fpr_target={gate_target:.6g} "
            f"next_weak={next_weak}"
        )
        cascade["stages"].pop()
        weak_count = next_weak


def main(config):
    """训练主循环。

    输入：
        config: 训练配置字典，包含 paths、data、training、detector。
        paths.output_model 省略时默认使用 local/models/cascade.npz；
        paths.checkpoint_model 省略时默认使用 output_model 的 .resume.npz；
        training.resume_from_checkpoint 为真且检查点存在时从断点继续。
    输出：
        无（把训练好的模型保存到磁盘）。

    流程：
        1. 读取配置，用 data.load_training_data 获取正样本路径、初始负样本、
           patch 校准集、整图扫描验证集和挖掘池；
        2. 加载特征表和元数据，选择训练特征子集；若启用断点续训，
           从检查点恢复已通过验收的级联、负样本池和上一轮指标；
        3. 外层循环：
           - 若已有级联，先用当前级联挖掘 hard negatives 作为本层负样本；
           - 从正样本路径中随机采样并缩放到 base_size，组装特征矩阵；
           - 内层循环训练 stage：patch 还有分辨力时用 patch 判据，
             patch 饱和后改用整图扫描集做每层减半判据；
             进入扫描判据后若弱分类器加满仍不达标，保留该层并停止训练，
             随后照常保存模型（patch 判据失败仍视为训练失败）；
           - 在 patch 校准集上校准新 stage 的阈值；
           - 接受后在整图扫描集上评估 FPR，更新上一轮指标；
           - 整图扫描完成后同时保存模型和可续训检查点
             （检查点只含已通过验收的层，失败层会在续训时重训）；
           - 总误检上界达标或达到最大层数时停止，否则进入下一层；
        4. 调用 save_cascade 保存模型。
    """
    # 1. 读取训练、数据与路径配置
    global STOP_REASON
    STOP_REASON = None
    training_cfg = config["training"]
    data_cfg = config["data"]
    paths_cfg = config["paths"]
    detector_cfg = dict(config["detector"])
    feature_table_path = paths_cfg["feature_table"]
    detector_cfg.setdefault("feature_table_path", feature_table_path)

    base_size = int(data_cfg.get("base_size", 24))
    training_feature_count = int(training_cfg.get("feature_count", 40000))
    target_fpr = float(training_cfg["target_window_false_positive_rate"])
    stage_fpr_target = float(training_cfg["stage_false_positive_ratio"])
    stage_dr_target = float(training_cfg["stage_detection_ratio"])
    max_stages = int(training_cfg.get("max_stage_count", 20))
    init_weak = int(training_cfg.get("weak_classifier_initial_count", 2))
    max_weak = int(training_cfg.get("weak_classifier_max_count", 200))
    weak_step = int(training_cfg.get("weak_classifier_step", 10))
    hard_neg_limit = int(training_cfg.get("hard_negative_batch_limit", 6000))
    hard_neg_per_image = int(
        training_cfg.get("hard_negative_per_image_limit", 10)
    )
    neg_update_mode = training_cfg.get(
        "hard_negative_update_mode", "replace"
    )
    neg_pool_limit = int(training_cfg.get("hard_negative_pool_limit", 20000))
    hard_neg_min_count = max(
        0, int(training_cfg.get("hard_negative_min_count", 0))
    )
    hard_neg_shortfall_action = training_cfg.get(
        "hard_negative_shortfall_action", "stop"
    )
    if hard_neg_shortfall_action not in {"stop", "supplement", "train"}:
        raise ValueError(
            "hard_negative_shortfall_action 必须是 "
            "stop、supplement 或 train"
        )
    calib_iters = int(
        training_cfg.get("threshold_calibration_iterations", 12)
    )
    previous_patch_fpr = float(
        training_cfg.get("initial_window_false_positive_rate", 1.0)
    )
    confidence = float(
        training_cfg.get("false_positive_rate_confidence_level", 0.95)
    )
    patch_gate_min_events = max(
        1, int(training_cfg.get("patch_gate_min_events", 5))
    )
    output_model_path = paths_cfg.get("output_model", "local/models/cascade.npz")
    checkpoint_path = Path(
        paths_cfg.get("checkpoint_model")
        or Path(output_model_path).with_suffix(".resume.npz")
    )
    resume_from_checkpoint = bool(
        training_cfg.get("resume_from_checkpoint", False)
    )

    # 2. 加载数据、特征表与元数据，挑选训练特征子集
    (
        positive_paths,
        initial_negatives,
        validation_set,
        scan_validation_set,
        nonface_paths,
    ) = data.load_training_data(data_cfg, paths_cfg)
    seed = int(data_cfg.get("seed", 42))
    positive_sample_count = max(
        1, int(data_cfg.get("positive_sample_count", 5000))
    )
    rng = np.random.default_rng(data_cfg.get("seed", 42))
    feature_table = feature.load_feature_table(feature_table_path)
    metadata = feature.load_feature_table_metadata(feature_table_path)

    total_features = len(feature_table)
    if training_feature_count >= total_features:
        training_feature_ids = list(range(total_features))
    else:
        step = total_features / training_feature_count
        training_feature_ids = [int(i * step) for i in range(training_feature_count)]

    cascade = {
        "base_size": base_size,
        "feature_table_version": metadata["version"],
        "feature_table_feature_count": metadata["feature_count"],
        "feature_table_sha256": metadata["sha256"],
        "stages": [],
    }

    def patch_matrix(patches):
        """批量计算一组窗口的特征矩阵（与逐窗口求值结果逐位一致）。"""
        return feature.normalized_feature_values_batch(
            feature_table, training_feature_ids, patches, base_size=base_size
        )

    def evaluate_current():
        return evaluate.evaluate_cascade_per_window(
            cascade, validation_set, detector_cfg
        )

    def calibrate_stage(stage, target_dr):
        """二分搜索当前层阈值，使 patch 校准集累计检出率达到 target_dr。"""
        high = float(stage["stage_threshold"])
        current = evaluate_current()
        if current.detection_rate >= target_dr:
            return current

        low, best_thr = 0.0, 0.0
        for _ in range(calib_iters):
            mid = (low + high) / 2.0
            stage["stage_threshold"] = mid
            current = evaluate_current()
            if current.detection_rate >= target_dr:
                best_thr, low = mid, mid
            else:
                high = mid
        stage["stage_threshold"] = best_thr
        return evaluate_current()

    # 3. 初始化负样本池；正样本在每层训练前重新采样。
    #    启用断点续训时从检查点恢复级联、负样本池和上一轮验收指标。
    negatives = list(initial_negatives)
    previous_dr = 1.0
    previous_scan_fpr = None
    if resume_from_checkpoint:
        if not checkpoint_path.exists():
            _log(
                f"resume_checkpoint_missing path={checkpoint_path} "
                f"action=start_from_scratch"
            )
        else:
            (
                resumed_cascade,
                previous_dr,
                previous_patch_fpr,
                previous_scan_fpr,
            ) = model_io.load_checkpoint(checkpoint_path)
            if resumed_cascade["base_size"] != base_size:
                raise ValueError(
                    f"检查点 base_size={resumed_cascade['base_size']} "
                    f"与配置 base_size={base_size} 不一致，无法续训"
                )
            if resumed_cascade["feature_table_sha256"] != metadata["sha256"]:
                raise ValueError(
                    "检查点使用的特征表与当前特征表不一致，无法续训"
                )
            cascade["stages"] = resumed_cascade["stages"]
            scan_text = (
                "none"
                if previous_scan_fpr is None
                else f"{previous_scan_fpr:.6g}"
            )
            _log(
                f"resume_checkpoint path={checkpoint_path} "
                f"stages={len(cascade['stages'])} "
                f"dr={previous_dr:.6f} "
                f"patch_fpr={previous_patch_fpr:.6g} "
                f"scan_fpr={scan_text}"
            )

    stage_config = _StageGateConfig(
        init_weak=init_weak,
        max_weak=max_weak,
        weak_step=weak_step,
        stage_dr_target=stage_dr_target,
        stage_fpr_target=stage_fpr_target,
        patch_gate_min_events=patch_gate_min_events,
        target_fpr=target_fpr,
        confidence=confidence,
        seed=seed,
    )

    # 4. 级联外层循环：训练 stage、整图扫描、保存、挖掘 hard negatives
    while len(cascade["stages"]) < max_stages:
        # 4.0 用当前级联在无脸图上挖掘 hard negatives，作为本层负样本。
        #     第一层之前没有级联，直接使用初始负样本。
        if cascade["stages"]:
            completed_stage = len(cascade["stages"])
            _log(
                f"stage={completed_stage} mining_start "
                f"images={len(nonface_paths)} limit={hard_neg_limit}"
            )
            new_negatives = collect_hard_negatives(
                cascade, nonface_paths, detector_cfg, hard_neg_limit,
                hard_neg_per_image, rng,
            )
            _log(
                f"stage={completed_stage} mining_end "
                f"hard_negatives={len(new_negatives)}"
            )
            if len(new_negatives) < hard_neg_min_count:
                shortfall = hard_neg_min_count - len(new_negatives)
                _log(
                    f"stage={completed_stage} hard_negatives={len(new_negatives)} "
                    f"below_min={hard_neg_min_count} "
                    f"action={hard_neg_shortfall_action}"
                )
                if hard_neg_shortfall_action == "stop":
                    STOP_REASON = "too_few_hard_negatives"
                    _log(
                        f"stop reason=too_few_hard_negatives "
                        f"stage={completed_stage}"
                    )
                    break
                if hard_neg_shortfall_action == "supplement":
                    seen = {patch.tobytes() for patch in new_negatives}
                    supplement = []
                    candidates = list(negatives) + list(initial_negatives)
                    for index in rng.permutation(len(candidates)):
                        patch = candidates[index]
                        key = patch.tobytes()
                        if key in seen:
                            continue
                        seen.add(key)
                        supplement.append(patch)
                        if len(supplement) >= shortfall:
                            break
                    new_negatives = list(new_negatives) + supplement
                    _log(
                        f"stage={completed_stage} supplemented={len(supplement)} "
                        f"hard_negatives={len(new_negatives)}"
                    )
            if not new_negatives:
                STOP_REASON = "no_hard_negatives"
                _log(f"stop reason=no_hard_negatives stage={completed_stage}")
                break
            if neg_update_mode == "merge":
                negatives = (negatives + new_negatives)[-neg_pool_limit:]
            else:
                negatives = new_negatives

        # 4.1 每层随机采样正样本并缩放，计算其特征矩阵
        positive_patches = data.sample_patches(
            positive_paths, positive_sample_count, base_size, rng
        )
        positive_matrix = patch_matrix(positive_patches)
        positive_labels = np.ones(len(positive_patches), dtype=np.int32)

        negative_matrix = patch_matrix(negatives)
        feature_matrix = np.vstack([positive_matrix, negative_matrix])
        labels = np.concatenate(
            [positive_labels, np.zeros(len(negatives), dtype=np.int32)]
        )

        # 4.2 内层循环：patch 还有分辨力时用 patch 判据；
        #     patch 饱和后改用整图扫描集做每层减半判据。
        outcome = _train_one_stage(
            cascade,
            feature_matrix,
            labels,
            training_feature_ids,
            calibrate_stage,
            scan_validation_set,
            detector_cfg,
            stage_config,
            previous_dr,
            previous_patch_fpr,
            previous_scan_fpr,
        )
        if not outcome.accepted:
            # 保留本层（其整图误检率仍是当前级联的最低值），停止外层循环。
            STOP_REASON = "scan_target_unreached"
            _log(
                f"stop reason=scan_target_unreached "
                f"stage={outcome.stage_index} "
                f"target={target_fpr:.6g} keep_stage=1"
            )
            break

        dr, patch_fpr = outcome.dr, outcome.patch_fpr
        current = outcome.current
        candidate_scan = outcome.scan
        candidate_scan_upper = outcome.scan_upper

        accepted_stage = len(cascade["stages"])
        previous_patch_fpr, previous_dr = patch_fpr, dr

        # 4.3 整图扫描验收：上界达到绝对目标才停止
        scan_evaluation = candidate_scan
        scan_upper = candidate_scan_upper
        if scan_validation_set and scan_evaluation is None:
            _log(
                f"stage={accepted_stage} scan_start "
                f"images={len(scan_validation_set)} reason=stop"
            )
            scan_evaluation = evaluate.evaluate_cascade_on_images(
                cascade, scan_validation_set, detector_cfg
            )
            scan_upper = evaluate.false_positive_rate_upper_bound(
                scan_evaluation, confidence=confidence, seed=seed
            )
            _log(
                f"stage={accepted_stage} scan_end "
                f"scan_fp={scan_evaluation.false_positive_count} "
                f"scan_windows={scan_evaluation.windows_scanned} "
                f"scan_fpr={scan_evaluation.false_positive_rate_per_window:.6g} "
                f"scan_fpr_upper={scan_upper:.6g} "
                f"target={target_fpr:.6g}"
            )
        patch_upper = None
        if scan_evaluation is not None:
            previous_scan_fpr = (
                scan_evaluation.false_positive_rate_per_window
            )
        elif not scan_validation_set:
            patch_upper = evaluate.false_positive_rate_upper_bound(
                current, confidence=confidence, seed=seed
            )

        # 4.4 整图扫描完成后，同时保存模型和可续训检查点
        model_io.save_cascade(cascade, output_model_path)
        _log(f"autosave stages={accepted_stage} model={output_model_path}")
        model_io.save_checkpoint(
            cascade,
            previous_dr,
            previous_patch_fpr,
            previous_scan_fpr,
            checkpoint_path,
        )
        _log(
            f"checkpoint_saved stages={accepted_stage} "
            f"path={checkpoint_path}"
        )

        # 4.5 停止判断：总误检上界达标或达到最大层数
        if scan_evaluation is not None:
            # 扫描结果与上界总是一起赋值；异常状态下跳过停止判断而非中断。
            if scan_upper is not None and scan_upper <= target_fpr:
                _log(
                    f"stop reason=target_fpr stage={accepted_stage} "
                    f"scan_fpr_upper={scan_upper:.6g}"
                )
                break
        elif not scan_validation_set:
            if patch_upper is not None and patch_upper <= target_fpr:
                _log(
                    f"stop reason=target_fpr stage={accepted_stage} "
                    f"patch_fpr_upper={patch_upper:.6g}"
                )
                break
        if len(cascade["stages"]) >= max_stages:
            _log(f"stop reason=stage_limit stage={accepted_stage}")
            break

    # 5. 保存最终级联模型
    model_io.save_cascade(cascade, output_model_path)
    _log(f"saved stages={len(cascade['stages'])} model={output_model_path}")
