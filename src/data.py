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


def load_patch(path, size):
    """读取单张图片并缩放到 size×size 的灰度 patch。

    阶段：训练时按路径采样正样本、构造初始负样本与验证集。
    对象：磁盘上的单张图片（尺寸任意）。
    输入：
        path: 图片路径。
        size: 输出边长。
    输出：
        size×size 的 uint8 灰度 patch。
    """
    image = load_image(path)
    resized = Image.fromarray(image).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    return np.array(resized, dtype=np.uint8)


def _random_patch_from_image(image, size, rng):
    """从已加载的图像中随机裁一个正方形窗口并缩放到 size×size。

    与 load_random_patch 的裁剪分布完全一致，只是复用已读入的图像，
    供一张图裁剪多个 patch 时避免重复读盘。
    """
    height, width = image.shape
    max_side = min(height, width)
    if max_side <= size:
        resized = Image.fromarray(image).resize(
            (size, size), Image.Resampling.BILINEAR
        )
        return np.array(resized, dtype=np.uint8)

    # 对数均匀选窗口边长，再随机选位置
    ratio = max_side / size
    side = int(round(size * ratio ** float(rng.uniform())))
    side = min(max(side, size), max_side)
    top = int(rng.integers(0, height - side + 1))
    left = int(rng.integers(0, width - side + 1))
    patch = image[top:top + side, left:left + side]
    resized = Image.fromarray(patch).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    return np.array(resized, dtype=np.uint8)


def load_random_patch(path, size, rng):
    """从单张图片中随机裁一个正方形窗口并缩放到 size×size。

    阶段：构造初始负样本与验证负样本。
    对象：任意尺寸的无脸原图。
    原理：窗口边长在 [size, min(H, W)] 上按对数均匀采样（近似检测时的
          多尺度分布），位置均匀随机；小图退化为整图缩放。
          与 hard negative 的 24×24 裁剪窗口保持同一分布。
    输入：
        path: 图片路径。
        size: 输出边长与最小窗口边长。
        rng: numpy 随机数生成器。
    输出：
        size×size 的 uint8 灰度 patch。
    """
    return _random_patch_from_image(load_image(path), size, rng)


def load_random_patches(path, count, size, rng):
    """从单张图片中随机裁 count 个互不相同的窗口。

    阶段：构造验证集负样本。
    对象：任意尺寸的无脸原图。
    原理：只读盘一次，重复调用 _random_patch_from_image，并按像素内容去重。
          小图（min(H, W) <= size）只能产生 1 个不同 patch，因此返回值
          可能少于 count；count 是上限而不是保证。
    输入：
        path: 图片路径。
        count: 每张图最多贡献的 patch 数。
        size: 输出边长与最小窗口边长。
        rng: numpy 随机数生成器。
    输出：
        不超过 count 个 size×size 的 uint8 灰度 patch 列表。
    """
    count = max(0, int(count))
    if count == 0:
        return []

    image = load_image(path)
    patches = []
    seen = set()
    max_attempts = max(count * 8, count + 8)
    for _ in range(max_attempts):
        if len(patches) >= count:
            break
        patch = _random_patch_from_image(image, size, rng)
        key = patch.tobytes()
        if key in seen:
            continue
        seen.add(key)
        patches.append(patch)
    return patches


# 二、样本目录加载与划分


def list_image_paths(folder):
    """列出目录下所有图片路径，按文件名排序。"""
    folder = Path(folder)
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def sample_patches(paths, count, size, rng):
    """从路径列表中随机不重复采样并缩放到 size×size。

    阶段：每层级联训练前采样正样本。
    输入：
        paths: 图片路径列表。
        count: 采样数量；超过列表长度时取全部。
        size: 输出边长。
        rng: numpy 随机数生成器。
    输出：
        size×size 的 uint8 灰度 patch 列表。
    """
    count = max(0, min(int(count), len(paths)))
    if count == 0:
        return []
    indices = rng.choice(len(paths), size=count, replace=False)
    return [load_patch(paths[index], size) for index in indices]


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


def load_training_data(data_config, paths_config):
    """加载训练与验证数据。

    阶段：级联训练开始前（train.main 第一步）。
    对象：paths_config["train_dir"] 指向的训练目录。
    原理：正样本只保留路径，每层训练时再随机采样并缩放到 base_size；
          无脸图按图像切分为三段：整图扫描验证集、patch 校准集、初始负样本，
          剩余图像作为 hard negative 挖掘池；
          扫描图与校准图不会进入挖掘池，避免验证集泄漏；
          patch 校准集每张图最多贡献 validation_negative_crops_per_image 个裁剪。
    输入：
        data_config: 数据切分与采样配置，包含 base_size、seed、
                     positive_sample_count、initial_negative_count、
                     validation_positive_ratio、validation_negative_image_count、
                     validation_negative_crops_per_image、
                     validation_scan_image_count。
        paths_config: 路径配置，包含 train_dir 与可选 validation_dir。
    输出：
        (positive_paths, initial_negatives, validation_set,
         scan_validation_set, nonface_paths)：
        positive_paths 为每层采样用的正样本路径；
        initial_negatives 为初始负样本 base_size×base_size patch 列表；
        validation_set 为固定 patch 校准集（负样本带 group）；
        scan_validation_set 为整图扫描验证集（无真值框的整图）；
        nonface_paths 为训练侧无脸图路径（仅挖掘池，不加载到内存）。
    """
    # 1. 读取配置、列出并打乱正负样本路径
    base_size = int(data_config.get("base_size", 24))
    validation_positive_ratio = float(
        data_config.get("validation_positive_ratio", 0.2)
    )
    positive_sample_count = max(
        1, int(data_config.get("positive_sample_count", 5000))
    )
    initial_negative_count = max(
        1, int(data_config.get("initial_negative_count", 5000))
    )
    validation_negative_image_count = int(data_config.get(
        "validation_negative_image_count",
        max(1, round(initial_negative_count * validation_positive_ratio)),
    ))
    validation_negative_image_count = max(1, validation_negative_image_count)
    validation_negative_crops_per_image = max(
        1, int(data_config.get("validation_negative_crops_per_image", 1))
    )
    validation_scan_image_count = max(
        0, int(data_config.get("validation_scan_image_count", 0))
    )
    rng = np.random.default_rng(data_config.get("seed", 42))

    train_dir = Path(paths_config["train_dir"])
    positive_paths = list_image_paths(train_dir / "face")
    nonface_paths = list_image_paths(train_dir / "non-face")
    if not positive_paths or not nonface_paths:
        raise ValueError("训练目录中必须同时提供 face/ 与 non-face/ 图片")

    order = rng.permutation(len(positive_paths))
    positive_paths = [positive_paths[i] for i in order]
    order = rng.permutation(len(nonface_paths))
    nonface_paths = [nonface_paths[i] for i in order]

    # 2. 无脸图按同一 offset 切分：扫描验证 -> patch 校准 -> 初始负样本 -> 挖掘池
    if validation_scan_image_count > len(nonface_paths):
        raise ValueError("validation_scan_image_count 超过无脸图数量")
    scan_negative_paths = nonface_paths[:validation_scan_image_count]
    offset = validation_scan_image_count

    validation_dir = paths_config.get("validation_dir")
    if validation_dir is not None:
        validation_dir = Path(validation_dir)
        validation_positive_paths = list_image_paths(validation_dir / "face")
        validation_negative_paths = list_image_paths(validation_dir / "non-face")
        if not validation_positive_paths or not validation_negative_paths:
            raise ValueError("验证目录中必须同时提供 face/ 与 non-face/ 图片")
        training_positive_paths = positive_paths
    else:
        validation_positive_count = max(
            1, round(positive_sample_count * validation_positive_ratio)
        )
        validation_positive_paths = positive_paths[:validation_positive_count]
        training_positive_paths = positive_paths[validation_positive_count:]

        if offset + validation_negative_image_count > len(nonface_paths):
            raise ValueError("validation_negative_image_count 超过剩余无脸图数量")
        validation_negative_paths = nonface_paths[
            offset:offset + validation_negative_image_count
        ]
        offset += validation_negative_image_count

    if offset + initial_negative_count > len(nonface_paths):
        raise ValueError("initial_negative_count 超过剩余无脸图数量")
    training_negative_paths = nonface_paths[offset:offset + initial_negative_count]
    mining_paths = nonface_paths[offset:]

    # 3. 加载初始负样本与 patch 校准集：正样本整图缩放，负样本随机裁剪
    initial_negatives = [
        load_random_patch(path, base_size, rng) for path in training_negative_paths
    ]
    validation_set = [
        {
            "image_id": f"face/{i}",
            "image": load_patch(path, base_size),
            "boxes": [(0, 0, base_size, base_size)],
        }
        for i, path in enumerate(validation_positive_paths)
    ]
    for i, path in enumerate(validation_negative_paths):
        group = f"nonface/{i}"
        patches = load_random_patches(
            path, validation_negative_crops_per_image, base_size, rng
        )
        validation_set.extend(
            {
                "image_id": f"{group}/{j}",
                "group": group,
                "image": patch,
                "boxes": [],
            }
            for j, patch in enumerate(patches)
        )

    # 4. 加载整图扫描验证集：只含无脸整图，不做裁剪
    scan_validation_set = [
        {
            "image_id": f"scan/{i}",
            "image": load_image(path),
            "boxes": [],
        }
        for i, path in enumerate(scan_negative_paths)
    ]

    return (
        training_positive_paths,
        initial_negatives,
        validation_set,
        scan_validation_set,
        mining_paths,
    )


def load_test_set(test_dir, base_size=24):
    """加载测试集。

    阶段：模型训练完成后的测试评估。
    对象：test_dir 指向的测试目录。
    输入：
        test_dir: 测试目录（含 face/ 与 non-face/）。
        base_size: 目标窗口边长。
    输出：
        (positives, negatives) 测试正负样本列表。
    """
    return load_patches(test_dir, base_size)


def load_mit_cmu_test_set(images_dir, annotations_path):
    """读取 MIT+CMU 正立测试图及矩形框，返回整图评估所需的样本列表。

    images_dir 是官方归档的解压根目录或本地 upright 目录。
    annotations_path 的每行是文件名和矩形框的 x1 y1 x2 y2 坐标。
    """
    images_dir = Path(images_dir)
    subsets = ("test", "test-low", "newtest")
    if not all((images_dir / subset).is_dir() for subset in subsets):
        subsets = ("A_CMU", "B_MIT", "C_CMU")
    paths = []
    for subset, expected_count in zip(subsets, (42, 23, 65)):
        images = list_image_paths(images_dir / subset)
        if len(images) != expected_count:
            raise ValueError(f"{images_dir / subset} 应包含 {expected_count} 张图，找到 {len(images)} 张")
        paths.extend(images)

    names = {path.stem.casefold() for path in paths}
    if len(names) != len(paths):
        raise ValueError("MIT+CMU 图像文件名重复，无法唯一匹配标注")
    boxes_by_name = {}
    annotations_path = Path(annotations_path)
    for line_number, line in enumerate(annotations_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            filename, left, top, right, bottom = line.split()
            x1, y1, x2, y2 = map(int, (left, top, right, bottom))
        except ValueError:
            raise ValueError(f"{annotations_path}:{line_number} 应为文件名和四个整数框坐标") from None
        name = Path(filename).stem.casefold()
        if name not in names or x2 <= x1 or y2 <= y1:
            raise ValueError(f"{annotations_path}:{line_number} 图片名或框尺寸无效")
        boxes_by_name.setdefault(name, []).append((x1, y1, x2 - x1, y2 - y1))
    if not boxes_by_name:
        raise ValueError(f"{annotations_path} 没有矩形框标注")

    return [
        {
            "image_id": path.relative_to(images_dir).as_posix(),
            "image": load_image(path),
            "boxes": boxes_by_name.get(path.stem.casefold(), []),
        }
        for path in paths
    ]
