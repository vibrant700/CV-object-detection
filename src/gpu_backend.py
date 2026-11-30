"""GPU 后端：用 PyTorch 在 CUDA 上执行单层 AdaBoost 的加权特征扫描。

本模块只替换 train_stage 的执行设备，算法与 numpy 实现保持一致：
每个特征只排序一次、逐轮扫描全部特征求加权错误、按同一种极性与阈值
语义选择最优弱分类器、按同样公式更新样本权重。返回结构与
train._train_stage_numpy 完全相同（feature_ids、polarities、thresholds、
alphas、stage_threshold）。

数值上特征值与阈值保持 float32，样本权重与加权错误按 float64 累加，
与 numpy 参考实现一致；两者只在浮点求和顺序上有极小差异。

torch 是可选依赖；没有 torch 或没有 CUDA 时 train.train_stage 自动回退
到 numpy 实现。
"""

import numpy as np

try:
    import torch
except ImportError:  # torch 未安装时回退到 numpy
    torch = None


# 单个特征块的元素数（特征数 × 样本数），控制中间数组的显存占用。
_CHUNK_ELEMENTS = 8_000_000


def is_available():
    """返回当前环境是否可以使用 CUDA 后端。"""
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def train_stage(feature_matrix, labels, weak_classifier_count, feature_ids):
    """训练单层 AdaBoost（CUDA 实现，语义与 _train_stage_numpy 一致）。"""
    feature_matrix = np.asarray(feature_matrix, dtype=np.float32)
    labels = np.asarray(labels)
    feature_ids = np.asarray(feature_ids, dtype=np.int64)

    n_samples, n_features = feature_matrix.shape
    if len(feature_ids) != n_features:
        raise ValueError("feature_ids 的长度必须等于特征矩阵的列数")
    if weak_classifier_count < 1:
        raise ValueError("weak_classifier_count 必须为正数")

    positive_np = labels == 1
    n_positives = int(positive_np.sum())
    n_negatives = n_samples - n_positives
    if n_positives == 0 or n_negatives == 0:
        raise ValueError("正负样本都必须非空")

    device = torch.device("cuda")
    dtype = torch.float32
    acc = torch.float64
    chunk = max(1, min(n_features, _CHUNK_ELEMENTS // max(1, n_samples)))
    starts = list(range(0, n_features, chunk))

    with torch.no_grad():
        # 1. 转置为 (特征, 样本)：GPU 上沿最后一维做排序与前缀和最快，
        #    数学上与 numpy 版逐列处理完全等价
        features = torch.empty((n_features, n_samples), dtype=dtype, device=device)
        for start in starts:
            end = min(start + chunk, n_features)
            block = torch.from_numpy(feature_matrix[:, start:end]).to(
                device=device, dtype=dtype
            )
            features[start:end].copy_(block.t())
        del block

        # 2. 每个特征只排序一次，M 轮弱分类器复用排序结果；存 int32 省显存
        orders = [
            torch.argsort(features[start:min(start + chunk, n_features)], dim=1).to(
                torch.int32
            )
            for start in starts
        ]

        # 3. 初始权重：正负样本各占总权重的一半
        positive = torch.from_numpy(positive_np).to(device=device)
        weights = torch.full(
            (n_samples,), 0.5 / n_negatives, dtype=acc, device=device
        )
        weights[positive] = 0.5 / n_positives
        signed_labels = positive.to(acc) * 2.0 - 1.0

        selected_columns = []
        polarities = []
        thresholds = []
        alphas = []

        # 4. 逐轮学习一个弱分类器
        for _ in range(weak_classifier_count):
            weights /= weights.sum()

            best_error = np.inf
            best_column = -1
            best_polarity = 0
            best_threshold = 0.0

            # 4.1 分块扫描所有特征
            for index, start in enumerate(starts):
                end = min(start + chunk, n_features)
                width = end - start
                ord64 = orders[index].to(torch.int64)
                block = features[start:end]

                values = torch.gather(block, 1, ord64)
                sorted_weights = weights[ord64]
                sorted_positive = positive[ord64]

                # 4.2 排序后的加权前缀和
                cumulative_positive = torch.cumsum(
                    sorted_weights * sorted_positive, dim=1
                )
                cumulative_negative = torch.cumsum(
                    sorted_weights * (~sorted_positive), dim=1
                )
                total_positive = cumulative_positive[:, -1:]
                total_negative = cumulative_negative[:, -1:]

                zeros = torch.zeros((width, 1), dtype=acc, device=device)
                cumulative_positive = torch.cat([zeros, cumulative_positive], dim=1)
                cumulative_negative = torch.cat([zeros, cumulative_negative], dim=1)

                # 4.3 两种极性的加权错误
                error_positive = cumulative_negative[:, :-1] + (
                    total_positive - cumulative_positive[:, :-1]
                )
                error_negative = cumulative_positive[:, :-1] + (
                    total_negative - cumulative_negative[:, :-1]
                )

                # 4.4 只保留 v[k] < v[k+1] 的切分点，阈值语义与 numpy 版一致
                valid = torch.cat(
                    [
                        torch.ones((width, 1), dtype=torch.bool, device=device),
                        values[:, :-1] < values[:, 1:],
                    ],
                    dim=1,
                )
                neg_inf = torch.full(
                    (width, 1), float("-inf"), dtype=dtype, device=device
                )
                threshold_positive = torch.cat([neg_inf, values[:, 1:]], dim=1)
                threshold_negative = torch.cat([neg_inf, values[:, :-1]], dim=1)

                error_positive = torch.where(valid, error_positive, float("inf"))
                error_negative = torch.where(valid, error_negative, float("inf"))

                rows_positive = torch.argmin(error_positive, dim=1)
                rows_negative = torch.argmin(error_negative, dim=1)
                columns = torch.arange(width, device=device)
                errors_positive = error_positive[columns, rows_positive]
                errors_negative = error_negative[columns, rows_negative]

                choose_positive = errors_positive <= errors_negative
                chunk_errors = torch.where(
                    choose_positive, errors_positive, errors_negative
                )
                chunk_thresholds = torch.where(
                    choose_positive,
                    threshold_positive[columns, rows_positive],
                    threshold_negative[columns, rows_negative],
                )

                j = int(torch.argmin(chunk_errors))
                chunk_error = float(chunk_errors[j])
                if chunk_error < best_error:
                    best_error = chunk_error
                    best_column = start + j
                    best_polarity = 1 if bool(choose_positive[j]) else -1
                    best_threshold = float(chunk_thresholds[j])

            # 4.5 由加权错误计算投票权重 alpha
            error = float(np.clip(best_error, 1e-12, 1.0 - 1e-12))
            alpha = 0.5 * float(np.log((1.0 - error) / error))

            selected_columns.append(best_column)
            polarities.append(best_polarity)
            thresholds.append(best_threshold)
            alphas.append(alpha)

            # 4.6 更新样本权重：分错的样本权重变大
            values = features[best_column]
            predictions = best_polarity * values < best_polarity * best_threshold
            weights *= torch.exp(
                -alpha * signed_labels * (2.0 * predictions.to(acc) - 1.0)
            )

    selected_columns = np.asarray(selected_columns, dtype=np.int64)
    alphas = np.asarray(alphas, dtype=np.float32)

    return {
        "feature_ids": feature_ids[selected_columns],
        "polarities": np.asarray(polarities, dtype=np.int8),
        "thresholds": np.asarray(thresholds, dtype=np.float32),
        "alphas": alphas,
        "stage_threshold": float(0.5 * np.sum(alphas)),
    }
