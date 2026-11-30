"""数据加载与准备。

所有模块通过本模块获取图像和样本：
- train 调用 load_training_data；
- detect 调用 load_image；
- evaluate 调用 load_test_set。

本模块是无状态加载器：只提供图像、样本和裁剪工具，
不持有级联训练中的负样本池，也不感知当前级联。
本模块不依赖 train、detect 或 feature。
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".pgm", ".png", ".webp"}


# 一、基础读图与裁剪缩放


def load_image(path):
    """加载单张灰度图。

    阶段：训练数据准备、预测读图与评估读图。
    对象：磁盘上的单张图片文件。
    输入：
        path: 图片路径。
    输出：
        H×W 的 uint8 灰度图数组。
    """
    with Image.open(path) as image:
        return np.array(image.convert("L"), dtype=np.uint8)


def crop_resize(image, box, size):
    """按框裁剪图像并缩放到指定大小。

    阶段：样本裁剪与难负样本（hard negative）提取。
    对象：原始灰度图与目标框 (x, y, w, h)。
    原理：将框截断到图像合法边界内，切片后用双线性插值缩放到 size×size。
    输入：
        image: 原始灰度图。
        box: (x, y, w, h)，原图坐标。
        size: 输出边长。
    输出：
        size×size 的 uint8 灰度 patch。
    """
    # 1. 将框截断到图像边界内并切片
    x, y, width, height = box
    left = max(0, math.floor(x))
    top = max(0, math.floor(y))
    right = min(image.shape[1], math.ceil(x + width))
    bottom = min(image.shape[0], math.ceil(y + height))

    # 2. 双线性缩放到 size×size
    resized = Image.fromarray(image[top:bottom, left:right]).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    return np.array(resized, dtype=np.uint8)


# 二、样本目录加载与划分


def load_patches(split_dir, base_size, deduplicate=False):
    """读取人脸与非人脸样本窗口，统一缩放到 base_size×base_size。

    阶段：训练数据加载与测试集加载。
    对象：包含 face/ 与 non-face/ 子目录的数据目录。
    原理：逐张读取灰度图，按需按像素内容去重，再双线性缩放到 base_size×base_size。
    输入：
        split_dir: 数据目录（如 data/train 或 data/test）。
        base_size: 目标窗口边长（默认 24）。
        deduplicate: 是否按像素内容去重。
    输出：
        (positives, negatives)，各为 base_size×base_size 的 uint8 patch 列表。
    """
    result = []
    for label in ("face", "non-face"):
        folder = Path(split_dir) / label
        patches = []
        seen = set()

        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            # 1. 读图并按需去重
            image = load_image(path)
            if deduplicate:
                pixel_key = image.tobytes()
                if pixel_key in seen:
                    continue
                seen.add(pixel_key)

            # 2. 统一缩放到 base_size×base_size
            resized = Image.fromarray(image).resize(
                (base_size, base_size), Image.Resampling.BILINEAR
            )
            patches.append(np.array(resized, dtype=np.uint8))

        result.append(patches)

    return tuple(result)


def _split_items(items, val_ratio, rng):
    """按比例随机将样本列表划分为 (train_items, val_items)。"""
    val_count = round(len(items) * val_ratio)
    order = rng.permutation(len(items))
    return [items[i] for i in order[val_count:]], [items[i] for i in order[:val_count]]


def load_training_data(config):
    """加载训练与验证数据。

    阶段：级联训练开始前（train.main 第一步）。
    对象：config["train_dir"] 指向的训练目录。
    原理：读取并去重正负样本，按 val_ratio 划出验证集用于层阈值校准。
    输入：
        config: 数据配置，包含 train_dir、base_size、val_ratio、seed。
    输出：
        (positives, initial_negatives, validation_set, nonface_images)。
    """
    # 1. 读取配置并加载训练正负样本
    base_size = int(config.get("base_size", 24))
    val_ratio = float(config.get("val_ratio", 0.2))
    rng = np.random.default_rng(config.get("seed", 42))
    positives, negatives = load_patches(config["train_dir"], base_size, deduplicate=True)

    # 2. 按 val_ratio 划分为训练集与验证集
    train_pos, val_pos = _split_items(positives, val_ratio, rng)
    train_neg, val_neg = _split_items(negatives, val_ratio, rng)

    # 3. 组装验证集（人脸框为整张 24×24，非人脸框为空）
    validation_set = [
        {"image_id": f"face/{i}", "image": img, "boxes": [(0, 0, base_size, base_size)]}
        for i, img in enumerate(val_pos)
    ] + [
        {"image_id": f"nonface/{i}", "image": img, "boxes": []}
        for i, img in enumerate(val_neg)
    ]

    return train_pos, train_neg, validation_set, []


def load_test_set(config):
    """加载测试集。

    阶段：模型训练完成后的测试评估（evaluate.main）。
    对象：config["test_dir"] 指向的测试目录。
    输入：
        config: 测试集配置，包含 test_dir 和可选 base_size。
    输出：
        (positives, negatives) 测试正负样本列表。
    """
    base_size = int(config.get("base_size", 24))
    return load_patches(config["test_dir"], base_size)
