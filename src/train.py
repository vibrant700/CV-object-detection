"""训练代码：主训练循环放在 main 中。

训练样本由 data 提供；特征由 feature 按需计算；
验证和 hard negative 扫描调用 detect/evaluate。
训练核心保持单尺度，尺度只出现在检测验证和负样本收集中。

main 是训练编排；其余函数为接口占位。
"""

from pathlib import Path

import numpy as np

from . import data, detect, evaluate, feature


_GPU_BACKEND = None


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
        for x, y, w, h, _score in scan.boxes:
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


def save_cascade(cascade, path):
    """保存训练产出的级联模型

    输入：
        cascade: 训练好的级联模型。
        path: 输出文件路径。
    输出：
        无（写入磁盘）。
    说明：
        约定保存到 model/cascade.npz；保存前创建 model/ 目录（若不存在）。
        保存 base_size、特征表版本/哈希、各层参数和阈值；
        与 detect.load_cascade 使用同一格式。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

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

    np.savez_compressed(path, **arrays)


def main(config):
    """训练主循环。

    输入：
        config: 训练配置字典，包含 data、train、detector、output_model。
        output_model 省略时默认使用 model/cascade.npz。
    输出：
        无（把训练好的模型保存到磁盘）。

    流程：
        1. 读取配置，用 data.load_training_data 获取正样本路径、初始负样本、
           验证集和无脸图路径；
        2. 加载特征表和元数据，选择训练特征子集；
        3. 外层循环：
           - 每层从正样本路径中随机采样并缩放到 base_size，计算特征矩阵；
           - 组装“正样本 + 当前负样本”的特征矩阵；
           - 内层循环训练 stage，逐步增加弱分类器数量，直到该层误检达标；
           - 在验证集上校准新 stage 的阈值；
           - 逐窗口评估总检出率/误检率；
           - 未达标则调用 collect_hard_negatives 打乱无脸图路径收集难负样本；
        4. 调用 save_cascade 保存模型。
    """
    # 1. 读取训练与检测配置
    train_cfg = config["train"]
    detector_cfg = dict(config["detector"])
    feature_table_path = train_cfg["feature_table_path"]
    detector_cfg.setdefault("feature_table_path", feature_table_path)

    base_size = int(train_cfg.get("base_size", 24))
    training_feature_count = int(train_cfg.get("training_feature_count", 40000))
    target_fpr = float(train_cfg["target_false_positive_rate_per_window"])
    stage_fpr_target = float(train_cfg["per_stage_false_positive_target"])
    stage_dr_target = float(train_cfg["per_stage_detection_target"])
    max_stages = int(train_cfg.get("maximum_stage_count", 38))
    init_weak = int(train_cfg.get("initial_weak_classifier_count", 2))
    max_weak = int(train_cfg.get("maximum_weak_classifier_count", 200))
    weak_step = int(train_cfg.get("weak_classifier_step", 10))
    hard_neg_limit = int(train_cfg.get("hard_negative_batch_limit", 6000))
    hard_neg_per_image = int(train_cfg.get("hard_negative_per_image_limit", 10))
    neg_update_mode = train_cfg.get("negative_update_mode", "replace")
    neg_pool_limit = int(train_cfg.get("negative_pool_limit", 20000))
    calib_iters = int(train_cfg.get("calibration_iterations", 12))
    prev_fpr = float(train_cfg.get("initial_false_positive_rate_per_window", 1.0))
    output_model_path = config.get("output_model", "model/cascade.npz")

    # 2. 加载数据、特征表与元数据，挑选训练特征子集
    data_cfg = config["data"]
    positive_paths, initial_negatives, validation_set, nonface_paths = (
        data.load_training_data(data_cfg)
    )
    positive_sample_count = max(1, int(data_cfg.get("positive_sample_count", 5000)))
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
        ev = evaluate.evaluate_cascade_per_window(cascade, validation_set, detector_cfg)
        return ev.detection_rate, ev.false_positive_rate_per_window

    def calibrate_stage(stage, target_dr):
        """二分搜索当前层阈值，使验证集累计检出率达到 target_dr。"""
        high = float(stage["stage_threshold"])
        dr, fpr = evaluate_current()
        if dr >= target_dr:
            return dr, fpr

        low, best_thr = 0.0, 0.0
        for _ in range(calib_iters):
            mid = (low + high) / 2.0
            stage["stage_threshold"] = mid
            dr, _ = evaluate_current()
            if dr >= target_dr:
                best_thr, low = mid, mid
            else:
                high = mid
        stage["stage_threshold"] = best_thr
        return evaluate_current()

    # 3. 初始化负样本池；正样本在每层训练前重新采样
    negatives = list(initial_negatives)

    # 4. 级联外层循环：逐层训练 stage、校准阈值、挖掘 hard negatives
    fpr, prev_dr = float("inf"), 1.0
    while fpr > target_fpr and len(cascade["stages"]) < max_stages:
        # 4.0 每层随机采样正样本并缩放，计算其特征矩阵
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

        # 4.1 内层循环：逐步增加弱分类器数量，直到该层检出率与误检率同时达标
        weak_count = init_weak
        while True:
            stage = train_stage(
                feature_matrix, labels, weak_count, training_feature_ids
            )
            cascade["stages"].append(stage)
            dr, fpr = calibrate_stage(stage, stage_dr_target * prev_dr)

            if fpr <= stage_fpr_target * prev_fpr and dr >= stage_dr_target * prev_dr:
                break
            if weak_count >= max_weak:
                raise RuntimeError("当前层无法同时达到误检率和检出率目标")

            cascade["stages"].pop()
            weak_count = min(weak_count + weak_step, max_weak)

        prev_fpr, prev_dr = fpr, dr
        if fpr <= target_fpr:
            break

        # 4.2 用当前级联在无脸图上挖掘 hard negatives，更新负样本池
        new_negatives = collect_hard_negatives(
            cascade, nonface_paths, detector_cfg, hard_neg_limit,
            hard_neg_per_image, rng,
        )
        if not new_negatives:
            break
        if neg_update_mode == "merge":
            negatives = (negatives + new_negatives)[-neg_pool_limit:]
        else:
            negatives = new_negatives

    # 5. 保存最终级联模型
    save_cascade(cascade, output_model_path)
