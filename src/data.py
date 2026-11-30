"""数据加载与准备。

所有模块通过本模块获取图像和样本：
- train 调用 load_training_data；
- detect 调用 load_image；
- evaluate 调用 load_test_set。

本模块是无状态加载器：只提供图像、样本和裁剪工具，
不持有级联训练中的负样本池，也不感知当前级联。
本模块不依赖 train、detect 或 feature。
"""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".pgm", ".png", ".webp"}


def load_image(path):
    """加载单张灰度图。

    输入：
        path: 图片路径。
    输出：
        H×W 的灰度图数组。
    """
    with Image.open(path) as image:
        return np.array(image.convert("L"), dtype=np.uint8)


def _clip_box(image, box):
    x, y, width, height = box
    if not all(math.isfinite(value) for value in box) or width <= 0 or height <= 0:
        raise ValueError(f"无效矩形：{box}")
    left = max(0, math.floor(x))
    top = max(0, math.floor(y))
    right = min(image.shape[1], math.ceil(x + width))
    bottom = min(image.shape[0], math.ceil(y + height))
    if right <= left or bottom <= top:
        raise ValueError(f"矩形与图像无交集：{box}")
    return left, top, right - left, bottom - top


def _load_faces(config):
    folder = Path(config["face_dir"])
    with Path(config["annotations_path"]).open(encoding="utf-8-sig") as source:
        annotations = json.load(source)
    faces = []
    for name, boxes in sorted(annotations.items()):
        path = folder / name
        image = load_image(path)
        try:
            clipped = [_clip_box(image, box) for box in boxes]
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        faces.append({"image_id": f"face/{name}", "image": image, "boxes": clipped})
    return faces


def _load_nonfaces(config):
    folder = Path(config["nonface_dir"])
    if not folder.is_dir():
        raise FileNotFoundError(f"无脸图目录不存在：{folder}")
    return [
        {"image_id": f"nonface/{path.relative_to(folder).as_posix()}",
         "image": load_image(path), "boxes": []}
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]


def _split_images(items, ratio, rng):
    if ratio == 0 or len(items) < 2:
        return items, []
    count = min(len(items) - 1, max(1, round(len(items) * ratio)))
    order = rng.permutation(len(items))
    return [items[i] for i in order[count:]], [items[i] for i in order[:count]]


def load_cbcl_patches(split_dir, base_size):
    """读取已处理的 CBCL 人脸和非人脸窗口。"""
    patches = []
    for label in ("face", "non-face"):
        folder = Path(split_dir) / label
        images = []
        for path in sorted(folder.glob("*.png")):
            image = load_image(path)
            if image.shape != (base_size, base_size):
                raise ValueError(f"CBCL 样本边长应为 {base_size}：{path}")
            images.append(image)
        if not images:
            raise FileNotFoundError(f"{folder} 没有 CBCL 图片，请先运行 scripts/data/prepare_cbcl.py")
        patches.append(images)
    return tuple(patches)


def load_training_data(config):
    """加载训练所需数据。

    输入：
        config: 数据配置，包含人脸目录、标注路径、无脸图目录、
                正负样本数量、train/val/test 划分方式和随机种子。
    输出：
        (positives, initial_negatives, validation_set, nonface_images)：
        positives 为 24×24 正样本 patch 列表；
        initial_negatives 为 24×24 初始负样本。配置 cbcl_train_dir 时，
        正负样本直接来自 CBCL 预裁剪图；否则从上述整图数据裁剪；
        validation_set 为验证集对象（人脸图/标注 + 无脸图）；
        nonface_images 为无脸原图列表，供 hard negative 挖掘使用。

        注意：这里只提供初始负样本；每层 hard negatives 由
        train.collect_hard_negatives 调用 detect 后生成，data 不负责更新负样本池。
    """
    base_size = int(config.get("base_size", 24))
    minimum_face_size = int(config.get("minimum_face_size", base_size))
    ratio = float(config.get("val_ratio", 0.2))
    if min(base_size, minimum_face_size) < 1 or not 0 <= ratio < 1:
        raise ValueError("边长必须大于零，val_ratio 必须在 [0, 1) 内")
    rng = np.random.default_rng(config.get("seed", 42))
    faces = _load_faces(config)
    for item in faces:
        item["boxes"] = [box for box in item["boxes"] if min(box[2:]) >= minimum_face_size]
    train_faces, val_faces = _split_images([item for item in faces if item["boxes"]], ratio, rng)
    train_nonfaces, val_nonfaces = _split_images(_load_nonfaces(config), ratio, rng)

    if ratio > 0 and not val_faces:
        raise ValueError("启用的验证集需要至少一个标注人脸")
    validation_set = val_faces + val_nonfaces
    nonface_images = [item["image"] for item in train_nonfaces]
    if "cbcl_train_dir" in config:
        positives, initial_negatives = load_cbcl_patches(config["cbcl_train_dir"], base_size)
        return positives, initial_negatives, validation_set, nonface_images

    positives = [crop_resize(item["image"], box, base_size)
                 for item in train_faces for box in item["boxes"]]
    if not positives:
        raise ValueError("训练集需要至少一个标注人脸")

    negative_count = int(config.get("initial_negative_count", 1000))
    if negative_count < 1:
        raise ValueError("初始负样本数必须大于零")
    sample_images = [image for image in nonface_images if min(image.shape) >= base_size]
    if not sample_images:
        raise ValueError(f"训练集需要边长至少为 {base_size} 的无脸图")
    initial_negatives = []
    for _ in range(negative_count):
        image = sample_images[rng.integers(len(sample_images))]
        height, width = image.shape
        side = int(rng.integers(base_size, min(height, width) + 1))
        x = int(rng.integers(width - side + 1))
        y = int(rng.integers(height - side + 1))
        initial_negatives.append(crop_resize(image, (x, y, side, side), base_size))

    return positives, initial_negatives, validation_set, nonface_images


def load_test_set(config):
    """加载测试集。

    输入：
        config: 测试集配置，包含人脸图目录、无脸图目录和标注路径。
    输出：
        测试集对象，包含图像和真值框，供 evaluate 使用。
    """
    return _load_faces(config) + _load_nonfaces(config)


def crop_resize(image, box, size):
    """按框裁剪图像并缩放到指定大小。

    输入：
        image: 原始灰度图。
        box: (x, y, w, h)，原图坐标。
        size: 输出边长。
    输出：
        size×size 的图像 patch。
    """
    if size < 1:
        raise ValueError("输出边长必须大于零")
    x, y, width, height = _clip_box(image, box)
    patch = image[y:y + height, x:x + width]
    resized = Image.fromarray(patch).resize((size, size), Image.Resampling.BILINEAR)
    return np.array(resized, dtype=np.uint8)
