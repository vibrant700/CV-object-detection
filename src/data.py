"""数据加载与准备。

所有模块通过本模块获取图像和样本：
- train 调用 load_training_data；
- detect 调用 load_image；
- evaluate 调用 load_test_set。

本模块是无状态加载器：只提供图像、样本和裁剪工具，
不持有级联训练中的负样本池，也不感知当前级联。
本模块不依赖 train、detect 或 feature。
"""


def load_image(path):
    """加载单张灰度图。

    输入：
        path: 图片路径。
    输出：
        H×W 的灰度图数组。
    """
    pass


def load_training_data(config):
    """加载训练所需数据。

    输入：
        config: 数据配置，包含人脸目录、标注路径、无脸图目录、
                正负样本数量、train/val/test 划分方式和随机种子。
    输出：
        (positives, initial_negatives, validation_set, nonface_images)：
        positives 为 24×24 正样本 patch 列表；
        initial_negatives 为随机位置/尺度采样的 24×24 初始负样本；
        validation_set 为验证集对象（人脸图/标注 + 无脸图）；
        nonface_images 为无脸原图列表，供 hard negative 挖掘使用。

        注意：这里只提供初始负样本；每层 hard negatives 由
        train.collect_hard_negatives 调用 detect 后生成，data 不负责更新负样本池。
    """
    pass


def load_test_set(config):
    """加载测试集。

    输入：
        config: 测试集配置，包含人脸图目录、无脸图目录和标注路径。
    输出：
        测试集对象，包含图像和真值框，供 evaluate 使用。
    """
    pass


def crop_resize(image, box, size):
    """按框裁剪图像并缩放到指定大小。

    输入：
        image: 原始灰度图。
        box: (x, y, w, h)，原图坐标。
        size: 输出边长。
    输出：
        size×size 的图像 patch。
    """
    pass
