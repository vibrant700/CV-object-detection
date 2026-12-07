# Viola-Jones 人脸检测

基于 Viola & Jones, *Robust Real-Time Face Detection*（IJCV 2004）的实现：Haar-like 特征 + 积分图 + AdaBoost + 级联 + 多尺度滑窗。

`src/data.py` 支持直接读取 CBCL 原始 `.pgm` / `.png` 样本与整图标注数据，`src/feature.py` 提供训练和检测共用的 Haar 特征求值。

## 目录结构

```
src/
├── data.py       # 数据加载与样本裁剪
├── feature.py    # 特征表加载、积分图、特征求值
├── train.py      # 单层 AdaBoost、级联训练、负样本收集
├── detect.py     # 模型加载、多尺度检测、NMS
├── detect_cpp.py # 可选 C++ 扫描后端封装
├── evaluate.py   # 框匹配、检出率/误检率、ROC
├── model_io.py   # 模型与断点续训检查点序列化
├── gpu_backend.py # CUDA AdaBoost 后端（可选）
├── progress.py   # 训练日志
└── cpp/          # C++ 扫描后端源码与编译产物
scripts/
├── prepare_features.py      # 离线生成特征表
├── train_cascade.py         # 带日志的训练入口
├── build_cpp_backend.py     # 编译 C++ 扫描加速动态库
└── export_web_model.py      # 导出 docs/ 前端模型与示例封面
configs/                   # 训练与评估配置
docs/                      # GitHub Pages 纯前端实时演示站（浏览器本地推理）
data/                      # 数据集（全部忽略不入库，结构见下文）
local/                     # 本地运行产物
├── models/                # 最终模型与训练检查点
├── cache/                 # 可重建的中间产物（特征表等）
├── logs/                  # 训练日志
├── evaluation/            # 评估结果
└── videos/                # 检测视频
```

## 目的

准备 CBCL 训练/测试窗口、论文使用的 MIT + CMU 正脸测试集，以及 Haar 特征表。以下命令在仓库根目录执行。

1. 安装依赖。`python -m pip install numpy pillow`
2. 将 CBCL 数据集解压到 `data/processed/cbcl/train/` 与 `data/processed/cbcl/test/`（含 `face/` 和 `non-face/` 子目录），`src/data.py` 会直接读取 `.pgm` / `.png` 并自动缩放到 24×24。
3. 整图测试时，解压 [MIT+CMU 原图](https://www.cs.cmu.edu/afs/cs/project/vision/vasc/idb/images/face/frontal_images/)，并准备 [矩形框标注](https://vision.cs.utexas.edu/378h-spring2017/assignments/a5/A5.html)中的 `ground_truth_bboxes_face_only.txt`。
4. 仓库已包含 Haar 特征表。需要重建时运行 `python scripts/prepare_features.py`。

### 数据集目录约定

`data/` 中的原始数据和派生训练集全部不入 Git（见 `.gitignore`），重新训练或评估前按如下结构放置：

```text
data/
├── raw/                 # 原始下载，尽量保持上游目录结构
│   ├── celeba/          # CelebA 原图与子集
│   ├── caltech/         # Caltech 原图（如 Caltech-101 / 256_ObjectCategories）
│   ├── cmu_mit/         # MIT+CMU 正立人脸测试集，含 annotations.txt
│   └── a5/              # 作业原始数据与标注脚本
└── processed/           # 由 raw 派生、可直接训练/评估的集合
    ├── cbcl/
    │   ├── train/       # face/ 与 non-face/ 的 24×24 窗口
    │   └── test/        # face/ 与 non-face/ 的 24×24 窗口
    ├── dataset_1/train/ # CBCL 正样本 + Caltech 负样本（gzh 划分）
    └── dataset_2/train/ # CBCL + 外部正样本 + Caltech 子集 + 外部无脸图（configs/train.json 默认）
```

- **24×24 窗口测试**：`data/processed/cbcl/test`；
- **整图测试**：`data/raw/cmu_mit`，标注文件为 `data/raw/cmu_mit/annotations.txt`（整图测试只保留此一份，避免重复）。

## 快速开始

1. 按上面的步骤准备数据和特征表。
2. **配置**：特征表统一放在 `paths.feature_table`，模型路径放在 `paths.output_model`；两者都有默认值。

   **先检查 `configs/train.json` 里的路径。** 评测配置统一放在 `configs/` 下（`eval_mit_cmu.json` / `eval_fast.json`）。按默认目录放数据时可以直接用。文件放在其他位置时，请把对应项改成自己的路径。相对路径以运行命令的目录为准，建议从仓库根目录运行。
   - **训练数据** 把 `paths.train_dir` 和 `paths.validation_dir` 改成自己的训练集和验证集路径，`validation_dir` 留为 `null` 时自动划分。
   - **测试数据** CBCL 路径用 `paths.test_dir`，MIT+CMU 路径用命令参数指定。
   - **模型与路径** 特征表或模型存放位置变动时，更新 `paths.feature_table` 和 `paths.output_model`。
3. **训练**：
   ```sh
   python scripts/train_cascade.py configs/train.json run_001
   ```
   日志写入 `local/logs/run_001.log`，退出码写入 `run_001.exit`。

   不需要日志包装时，也可以直接调用 `src.train.main(config)`。
4. **评估**：测分类窗口选 `cbcl`，测论文的正立整图选 `mit-cmu`。

   ```sh
   python -m src.evaluate --test-set cbcl
   python -m src.evaluate --test-set mit-cmu --images data/raw/cmu_mit --annotations data/raw/cmu_mit/annotations.txt
   ```

   从仓库根目录运行，按本机替换图片和标注路径。需要时加 `--model` 指定权重，或加 `--config` 指定配置。整图结果默认写入 `local/evaluation/mit_cmu/`，可用 `--output-dir` 改路径。
5. **预测**：直接调用 `src.detect.detect_image(image, cascade, detector_config)`。

## 实时演示（GitHub Pages）

项目提供**零后端、浏览器本地推理**的在线演示站（位于 `docs/`）：

- **在线访问**：https://vibrant700.github.io/CV-object-detection/
- **离线本地预览**：无需安装 Flask，直接运行 `python -m http.server -d docs 8765` 后打开 http://127.0.0.1:8765 。
- **示例**播放 `docs/samples/` 中预置的「客厅观赛」和「多场景合集」；**上传 / 摄像头**由 `docs/vj_worker.js` 加载 `docs/model/model2.json`（61 KB）在浏览器本地完成实时检测，画面不离开本机。
- 训练出新权重或增删 `docs/samples/` 示例视频后，运行 `python -m scripts.export_web_model` 即可重新导出前端模型与封面清单。
- 命令行批量检测或评测时，若电脑上有 `g++`，可运行 `python scripts/build_cpp_backend.py` 编译 C++ 加速后端。

## MIT+CMU 评测结果（`model2.npz`）

在 MIT+CMU 正立测试集（130 张图，511 张人脸，`match_iou_threshold = 0.5`）上，使用同一份 15 层模型 `model2.npz`（共 1,075 个弱分类器，验证集 `DR = 86.8%`、`scan_fpr = 2.00 × 10⁻⁶`）对比不同检测与后处理配置：

| 配置说明 | `scale_step / step / min_win` | `iou / min_neighbors / box_scale` | Recall | Precision | F1 | FP | ROC（FP ≤ 10 / 50 / 95 / 167） |
|---|---|---|---|---|---|---|---|
| 原基线（`configs/train.json`） | `1.25 / 2.0 / 24` | `0.30 / 1 / 1.00` | 20.16% | 27.11% | 23.12% | 277 | `0.0% / 3.3% / 9.0% / 14.1%` |
| 细扫（未做框对齐对照） | `1.12 / 1.0 / 20` | `0.30 / 3 / 1.00` | 23.29% | 28.13% | 25.48% | 304 | `0.0% / 3.1% / 5.7% / 12.5%` |
| 快速演示（`configs/eval_fast.json`） | `1.25 / 2.0 / 24` | `0.30 / 2 / 0.68` | 42.07% | **94.30%** | 58.19% | **13** | `32.5% / 42.1% / 42.1% / 42.1%` |
| **最佳评测（`configs/eval_mit_cmu.json`）** | **`1.10 / 1.0 / 18`** | **`0.25 / 4 / 0.72`** | **73.97%** | **93.10%** | **82.44%** | **28** | **`60.9% / 74.0% / 74.0% / 74.0%`** |

> 表中指标为重构后使用当前 `model2.npz` 重新评测的结果；“细扫”行使用表中的检测参数临时组合，未单独保存为配置文件。
>
> 说明：由于训练正样本（CelebA）裁剪框包含额头与下巴，边长比 MIT+CMU 关键点紧密标注框系统性偏大（中位比值约 `1.53×`），配合 `min_neighbors` 群组坐标平均与 `box_scale` 框口径对齐后，精确定位与 ROC 指标明显提升。

## 文件与模型路径

本地运行产物统一放在 `local/`（与 `src/` 同级）：

```
local/
├── models/      # 最终模型与断点续训检查点
├── cache/       # 可重建的中间产物（特征表）
├── logs/        # 训练日志
├── evaluation/  # 评估结果
└── videos/      # 检测视频
```

模型路径约定：

- 当前配置使用的模型是 `local/models/model2.npz`，检查点为 `local/models/model2.resume.npz`。
- 训练配置的 `paths.output_model` 省略时默认使用 `local/models/cascade.npz`；建议显式写出。
- `model_io.save_cascade` 负责在保存前创建目标目录。
- 检测和评估用 `model_io.load_cascade`（经 `detect.load_cascade`）从同一路径加载。
- 模型文件不保存尺度参数；特征表单独放在 `local/cache/feature_table.npz`。
- `local/` 下除 `cache/feature_table.npz` 外均不入库。

## 特征表与 `prepare_features.py`

`prepare_features.py` 是**自包含的离线预处理脚本**，不导入 `src.feature`，也不会被训练或检测自动调用。它只生成文件产物：

```
prepare_features.py
  → enumerate_features(24)   # 脚本内部
  → save_feature_table(...)       # 脚本内部
  → local/cache/feature_table.npz
        │
        ├─ train.main 通过 paths.feature_table 注入 feature_table_path
        └─ detect.scan_image 通过 feature_table_path 读取
```

特征表只存几何信息：每个特征的 2~4 个矩形、矩形角点、白区/灰区符号，特征 ID 为下标。**不存特征值**；训练和检测时现场用积分图计算。

特征表同时保存 `base_size`、`version`、`feature_count`、`sha256`；训练和检测加载时校验，避免 24×24 特征表配 32×32 模型。

`feature` 模块只保留 `load_feature_table`、`load_feature_table_metadata` 和运行时求值函数，不负责枚举或保存。


## 整体流程

### 训练

1. **数据准备**
   - 正样本：按标注裁剪、留余量、缩放到 24×24。
   - 初始负样本：无脸图随机位置/尺度采样 24×24。
   - 验证集用于阈值校准和整体评估；测试集只用于最终评估。
   - 单独保留无脸图池，供 hard negative 挖掘。

2. **特征几何**
   - 在 24×24 内枚举所有 Haar-like 特征，保存特征表。
   - 训练、检测、评估共用同一份表。

3. **特征求值**
   - 每个 24×24 patch 算两张积分图：原图和平方图。
   - 特征值 = 白区像素和 − 灰区像素和，再除以窗口标准差。
   - 训练阶段 window_scale=1；特征值组成 `样本×参与训练的特征数` 矩阵。
   - 全量 162,336 特征 × 万级样本过大；训练配置用 `training.feature_count` 选择特征子集，矩阵只保留该子集。

4. **单层 AdaBoost**
   - 每轮选加权误差最小的“单特征 + 极性 + 阈值”弱分类器。
   - 更新样本权重，多轮后加权投票成一个 stage。
   - 默认 stage 阈值为 `0.5 × Σalpha`，之后在验证集上调整。

5. **级联训练**
   - 负样本集初始化为初始负样本。
   - 每层：组装“正样本 + 当前负样本” → 训练 stage → 追加到 cascade → 验证集调阈值 → 逐窗口评估检出率/误检率（不做 NMS）。
   - 该层误检不达标：增加弱分类器数量，丢掉该层重训。
   - 总误检不达标：先保存模型与检查点，再用当前级联挖 hard negatives，更新负样本集，继续下一层。
   - 正样本固定；每层都是新的 AdaBoost；前几层训练好后不再修改。

6. **Hard negative**
   - 当前 cascade 在无脸图上多尺度扫描，取通过全部层的误检窗口。
   - 裁剪并缩放到 24×24，去重、限量，作为下一层负样本。
   - 负样本可替换或与旧负样本合并；单次训练可只放内存。

7. **保存顺序与停止**
   - 每层通过验收后，先在整图扫描集上更新 FPR 指标，然后**同时**写模型 `output_model`（`autosave`）和检查点 `checkpoint_model`（`checkpoint_saved`）。
   - 检查点包含已通过验收的级联，以及上一层累计检出率/patch FPR/整图扫描 FPR 三个标量；hard negative 池不落盘，续训时重新挖掘。检查点只包含通过的层，失败层不会被写入，因此续训时会用新的配置重训该层。
   - 写完检查点后才判断停止：总误检上界达标或达到最大层数时停止；否则进入下一轮，先用当前级联挖掘 hard negatives，再训练下一层。
   - 保存 `base_size`、特征表版本/特征数/哈希、各层特征/阈值/alpha/stage 阈值。
   - 不保存检测时的尺度参数（`scale_step`、`step_base_pixels` 等）。

8. **断点续训**
   - 把 `training.resume_from_checkpoint` 设为 `true` 后重新运行；若检查点存在，从已通过验收的层继续训练。检查点保存于挖掘负样本之前，因此续训时会先补做该层之后的负样本挖掘，再训练下一层。
   - `max_stage_count`、`weak_classifier_*`、`stage_*_ratio`、目标误检率、hard negative 参数等都可以改，续训会按新配置训练后续层与失败层。
   - `base_size` 或特征表哈希与检查点不一致时会报错拒绝续训（层参数已不兼容）；`feature_count` 变化不影响已有层，只影响后续层的特征子集。
   - 检查点文件与模型文件格式兼容，也可直接作为模型加载；续训日志会打印恢复的层数和上一轮指标。

### 预测

1. 加载 cascade 和特征表，读入灰度图。
2. 生成尺度序列（如 1、1.25、1.5625…），参考 OpenCV `CascadeClassifier::detectMultiScale` 采用**图像金字塔**策略：
   - 逐层按缩放倍数缩小图像，每层重新计算原图积分图和平方积分图。
   - 窗口固定为 `base_size × base_size`（默认 24×24，`window_scale=1.0`），以 `step_base_pixels` 步长滑窗。
   - 级联逐层判断，任一层拒绝立即丢弃；每层返回分数，最后一层分数用于 ROC 和 NMS。
   - 通过级联的窗口按当前缩放倍数映射回原图坐标。
3. 按分数和 IoU 做 NMS 合并重叠框，输出最终结果。

预测需要模型 + 特征表，不依赖训练代码。不同大小的人脸都通过图像金字塔缩放到 24×24 检测，不需要训练多个模型。

### 评估

评估分三种口径：

- patch 校准：`evaluate_cascade_per_window` 对 24×24 校准 patch 批量过级联。`false_positive_rate_per_negative_window` 用负窗口作分母，用于每层阈值校准和每层验收；当 patch 上的期望误报数低于 `training.patch_gate_min_events` 时，每层验收自动改用整图扫描 FPR 的减半判据。`false_positive_rate_per_window` 保留“全部窗口作分母”的部署口径。
- 整图扫描验收：`evaluate_cascade_on_images` 对留出的完整无脸图调用 `scan_image`（不做 NMS），统计 `通过窗口 / 扫描窗口`。`false_positive_rate_upper_bound` 按图像聚类给出置信上界，只有上界达标才停止训练。进入整图扫描判据后，若某层在弱分类器加满后仍达不到减半目标，训练停止但保留该层并照常保存模型（`STOP_REASON=scan_target_unreached`），不会丢弃已训练的层。
- 测试侧：`evaluate_detector` 用 `detect_image`（含 NMS）输出每图检测结果，再统计检出率和 ROC。

### 模块边界

| 模块 | 职责 | 依赖 |
|---|---|---|
| `data` | 图像、样本、验证/测试集、裁剪缩放 | 无 |
| `feature` | 特征表加载、积分图、特征求值 | 无 |
| `model_io` | 模型与断点续训检查点的序列化 | 无（numpy） |
| `detect` | 模型加载、多尺度扫描、级联判断、NMS | `data`、`feature`、`model_io` |
| `train` | 数据组装、AdaBoost、级联训练、负样本池 | `data`、`feature`、`model_io`、`detect`、`evaluate` |
| `evaluate` | 测试集评估、匹配、ROC | `data`、`detect` |

- `data` 无状态，不持有负样本池。
- `detect` 不依赖训练代码；`evaluate` 不依赖 `train`。
- 训练可以调用检测做验证和挖负样本，反向不允许。

## 函数参考

### `src/feature.py`

| 函数 | 作用 | 调用时机 | 输入 → 输出 |
|---|---|---|---|
| `integral_images` | 原图/平方积分图 | 训练每 patch；检测整图或每层 | `image` → `(integral, squared_integral)` |
| `load_feature_table` | 加载特征表 | 训练开始；检测扫描前 | `path` → `feature_table` |
| `load_feature_table_metadata` | 读取特征表元数据 | 加载特征表后校验 | `path` → `{version, base_size, feature_count, sha256}` |
| `normalized_feature_values` | 批量归一化特征值 | 训练建矩阵；检测窗口 | `feature_table, feature_ids, integral, squared_integral, window_x, window_y, window_scale, base_size=24` → 一维数组 |

### `src/data.py`

| 函数 | 作用 | 调用时机 | 输入 → 输出 |
|---|---|---|---|
| `load_image` | 读灰度图 | 预测 | `path` → `image` |
| `load_training_data` | 加载训练数据 | 训练开始 | `data_config, paths_config` → `positives, initial_negatives, validation_set, scan_validation_set, nonface_images` |
| `crop_resize` | 裁剪并缩放 | 数据准备；挖负样本 | `image, box, size` → `patch` |

### `src/train.py`

| 函数 | 作用 | 调用时机 | 输入 → 输出 |
|---|---|---|---|
| `train_stage` | 训练单层 AdaBoost | 每层训练/重训 | `feature_matrix, labels, weak_classifier_count, feature_ids` → `stage` |
| `collect_hard_negatives` | 挖误检负样本 | 每层后总误检未达标 | `cascade, nonface_images, detector_config, hard_negative_batch_limit` → `patches` |
| `main` | 训练主循环 | 入口 | `config` → 文件 |

### `src/model_io.py`

| 函数 | 作用 | 调用时机 | 输入 → 输出 |
|---|---|---|---|
| `save_cascade` | 保存模型 | 每层通过验收；训练结束 | `cascade, path` → 文件 |
| `load_cascade` | 加载模型 | 检测、评估 | `path` → `cascade` |
| `save_checkpoint` | 保存断点续训状态（不含负样本池） | 每层整图扫描后 | `cascade, previous_*, path` → 文件 |
| `load_checkpoint` | 加载断点续训状态 | 训练开始前 | `path` → `cascade, previous_*` |

### `src/detect.py`

| 函数 | 作用 | 调用时机 | 输入 → 输出 |
|---|---|---|---|
| `load_cascade` | 加载模型 | 检测、评估 | `path` → `cascade` |
| `cascade_score` | 逐层级联判断并返回分数 | `evaluate_patches` 每窗口 | `cascade, feature_evaluator` → `(accepted, score)` |
| `scan_image` | 多尺度扫描 | `detect_image`；挖负样本 | `image, cascade, config` → `ScanResult(boxes, windows_scanned)` |
| `detect_image` | scan_image + NMS | 用户检测；评估 | `image, cascade, config` → 最终框列表 |

### `src/evaluate.py`

| 函数 | 作用 | 调用时机 | 输入 → 输出 |
|---|---|---|---|
| `match_image_detections` | 检测框与真值匹配 | 两个评估函数内部 | `detections, ground_truth, iou_threshold` → `MatchResult` |
| `evaluate_cascade_per_window` | patch 校准集评估（24×24 走批量路径） | 训练/校准/挖负样本 | `cascade, dataset, detector_config` → `Evaluation`（检出率/两种误检率/负窗口分组） |
| `evaluate_cascade_on_images` | 整图扫描验证集评估 | 每层扫描验收 | `cascade, dataset, detector_config` → `Evaluation` |
| `false_positive_rate_upper_bound` | 按图像聚类的 FPR 置信上界 | 停止判据 | `evaluation, confidence=0.95` → 上界 |
| `evaluate_detector` | 测试侧每图评估 | 评估入口 | `cascade, dataset, detector_config` → `(detection_rate, false_positive_count, detections_by_image)` |
| `compute_roc` | ROC 曲线 | 评估入口 | `detections_by_image, ground_truth_by_image, false_positive_counts, iou_threshold=0.5` → ROC 数据 |
| `main` | 评估入口 | 入口 | 配置 → 指标 |

### `scripts/prepare_features.py`

| 函数 | 作用 | 调用时机 | 输入 → 输出 |
|---|---|---|---|
| `enumerate_features` | 枚举全部特征矩形 | 脚本内部，预处理一次 | `base_size` → `feature_table` |
| `save_feature_table` | 保存特征表 + 元数据 | 脚本内部，枚举之后 | `feature_table, path, base_size` → 文件 |
| `main` | 预处理入口 | 训练前一次 | `base_size=24, output_path=...` → 文件 |

## 性能与向量化

- **积分图**：每张图只算一次，矩形和用四个角点；平方积分图用 int64/float64。
- **特征枚举**：离线一次，特征表用紧凑数组，不在训练/检测时重复枚举。
- **特征求值**：批量计算，用高级索引读取角点；训练用 `training.feature_count` 控制列数，必要时再按样本/特征分块；检测只算当前层需要的特征；窗口标准差每窗口只算一次。
- **AdaBoost**：按特征排序 + 前缀和找阈值；排序索引复用；权重和投票向量化；正样本特征值缓存。
- **检测**：整图积分图复用；`scan_image` 每尺度把窗口按 chunk 批量向量化求值，级联早停用存活掩码实现；`windows_scanned` 按窗口位置统计；NMS 用分数和向量化 IoU 矩阵。
- **内存**：图像 uint8、特征矩阵 float32；全量 162,336 特征 × 万级样本约 9.3 GiB，不能直接全量 `np.stack`；不要落盘特征值矩阵；hard negatives 去重限量。
- **避免**：每窗口重建积分图、逐像素 Python 循环、每轮重算特征值、检测时先算全部特征。

## 训练配置

```python
config = {
    "paths": {...},
    "data": {...},
    "training": {...},
    "detector": {...},
    "evaluation": {...},
}
```

`paths` 关键项：`train_dir`、`validation_dir`、`test_dir`、`feature_table`、`output_model`、`checkpoint_model`（断点续训检查点，省略时默认取 `output_model` 同名的 `.resume.npz`）。

`data` 关键项：`base_size`、`seed`、`positive_sample_count`、`initial_negative_count`、`validation_positive_ratio`（正样本验证比例）、`validation_negative_image_count`（patch 校准图数）、`validation_negative_crops_per_image`（每图裁剪数）、`validation_scan_image_count`（整图扫描验证图数）。

`training` 关键项：`feature_count`（默认 40000）、`resume_from_checkpoint`（为真时从检查点续训）、`max_stage_count`、`stage_detection_ratio`、`stage_false_positive_ratio`、`patch_gate_min_events`、`weak_classifier_initial_count`、`weak_classifier_max_count`、`weak_classifier_step`、`threshold_calibration_iterations`、`initial_window_false_positive_rate`、`target_window_false_positive_rate`、`false_positive_rate_confidence_level`、`hard_negative_batch_limit`、`hard_negative_per_image_limit`、`hard_negative_update_mode`、`hard_negative_pool_limit`、`hard_negative_min_count`（低于该数量时停止或补充）、`hard_negative_shortfall_action`（`stop` / `supplement` / `train`）。

`detector` 关键项：`scale_step`、`step_base_pixels`、`min_window_pixels`、`max_window_pixels`、`nms_iou_threshold`（NMS 阈值）、`match_iou_threshold`（评估真值匹配阈值）。

**评估口径**：patch 校准用 `evaluate_cascade_per_window`，每层验收看负窗口 FPR；整图扫描验收用 `evaluate_cascade_on_images` + `false_positive_rate_upper_bound`；测试侧用 `evaluate_detector`（含 NMS）返回每图指标。三种口径不要混用。

## 实现顺序

1. ~~`scripts/prepare_features.py`（枚举 + 保存）+ `feature.load_feature_table`、`load_feature_table_metadata`~~（已完成）
2. ~~`feature.integral_images`~~（已完成）
3. `feature.normalized_feature_values`
4. `data` 四个函数
5. `train.train_stage`、`train.collect_hard_negatives`
6. `detect.load_cascade`、`cascade_score`、`scan_image`、`detect_image`
7. `evaluate.match_image_detections`、`evaluate_cascade_per_window`、`evaluate_detector`、`compute_roc`
8. `model_io.save_cascade`、各模块 `main`

两条边界始终成立：

- 特征表只存几何，特征值现场算。
- 训练是单尺度的；尺度只出现在检测、验证和负样本收集中。
