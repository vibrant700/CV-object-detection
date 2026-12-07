# 数据集说明

本目录中的原始数据和派生训练集不入 Git（见根目录 `.gitignore`）。重新训练或评估前，按下面的约定放置数据。

## 目录约定

```text
data/
├── raw/                 # 原始下载，尽量保持上游目录结构
│   ├── celeba/          # CelebA 原图与子集
│   ├── caltech/         # Caltech 101 原图（原 celtch）
│   ├── cmu_mit/         # MIT+CMU 正立人脸测试集，含 annotations.txt
│   └── a5/              # 作业原始数据与标注脚本
└── processed/           # 由 raw 派生、可直接训练/评估的集合
    ├── cbcl/
    │   ├── train/       # face/ 与 non-face/ 的 24×24 窗口
    │   └── test/        # face/ 与 non-face/ 的 24×24 窗口
    ├── dataset_1/train/
    └── dataset_2/train/
```

## 各训练集

- `dataset_1`：正样本为 CBCL 训练集有脸图；负样本从 Caltech 随机抽取（gzh 划分）。
- `dataset_2`：正样本为 CBCL 训练集有脸图加外部有脸图；负样本为 Caltech 子集加外部无脸图。当前 [`configs/train.json`](../configs/train.json) 使用该集合。
- `dataset_3`：曾计划使用纯外部正负样本，当前工作区未保留。

## 测试集

- 24×24 窗口测试：`processed/cbcl/test`。
- 整图测试：`raw/cmu_mit`，标注文件为 `raw/cmu_mit/annotations.txt`。

原 `dataset_1/test` 与 `dataset_2/test` 和 `raw/cmu_mit` 内容完全重复，已删除；整图测试只保留 `raw/cmu_mit` 一份。

## 说明

- 数据不随仓库分发；克隆后需按 [`README.md`](../README.md) 中的链接下载，或从本地备份恢复。
- 原 `数据集说明.txt` 的内容已合并到本文件。
