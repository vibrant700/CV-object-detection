"""导出纯前端 GitHub Pages 所需的紧凑模型 JSON 与示例视频封面。"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from src import detect, feature

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
MODEL_PATH = ROOT / "model" / "model2.npz"
FT_PATH = ROOT / "cache" / "feature_table.npz"
STATIC_SRC = ROOT / "src" / "demo" / "static"
SAMPLES_SRC = ROOT / "output" / "demo_videos"


# 一、导出紧凑级联模型


def export_model(model_path, feature_table_path, out_path):
    """将模型实际用到的弱分类器几何与参数展平导出为紧凑 JSON。"""
    # 1. 加载级联模型与特征表
    cascade = detect.load_cascade(model_path)
    ft = feature.load_feature_table(feature_table_path)

    # 2. 按层展平所有弱分类器的矩形坐标、符号、极性、阈值与权重
    rects = []
    signs = []
    counts = []
    polarities = []
    thresholds = []
    alphas = []
    offsets = [0]
    stage_thresholds = []

    for stage in cascade["stages"]:
        ids = np.asarray(stage["feature_ids"], dtype=np.intp)
        stage_rects = ft._rects[ids]
        stage_signs = ft._signs[ids]
        stage_counts = (stage_signs != 0).sum(axis=1)
        for idx in range(len(ids)):
            rc = int(stage_counts[idx])
            counts.append(rc)
            for r in range(rc):
                rects.extend(int(v) for v in stage_rects[idx, r])
                signs.append(int(stage_signs[idx, r]))
        polarities.extend(int(v) for v in stage["polarities"])
        thresholds.extend(round(float(v), 6) for v in stage["thresholds"])
        alphas.extend(round(float(v), 6) for v in stage["alphas"])
        offsets.append(offsets[-1] + len(ids))
        stage_thresholds.append(round(float(stage["stage_threshold"]), 6))

    payload = {
        "model": model_path.name,
        "base_size": int(cascade["base_size"]),
        "stage_count": len(cascade["stages"]),
        "weak_count": offsets[-1],
        "offsets": offsets,
        "stage_thresholds": stage_thresholds,
        "counts": counts,
        "rects": rects,
        "signs": signs,
        "polarities": polarities,
        "thresholds": thresholds,
        "alphas": alphas,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out_path.stat().st_size


# 二、复制静态资源与示例视频


def export_assets():
    """复制前端样式/图标与示例视频，并生成示例视频封面图。"""
    (DOCS_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "samples").mkdir(parents=True, exist_ok=True)

    for name in ("demo.css", "mascot.js"):
        shutil.copy2(STATIC_SRC / name, DOCS_DIR / name)
    shutil.copy2(
        STATIC_SRC / "assets" / "yellow-smiley.png",
        DOCS_DIR / "assets" / "yellow-smiley.png",
    )

    samples_meta = []
    if SAMPLES_SRC.is_dir():
        for video_path in sorted(SAMPLES_SRC.glob("*.mp4"), key=lambda p: p.name.casefold()):
            dst_video = DOCS_DIR / "samples" / video_path.name
            shutil.copy2(video_path, dst_video)

            poster_name = f"{video_path.stem}.jpg"
            cap = cv2.VideoCapture(str(video_path))
            ok, frame = cap.read()
            cap.release()
            if ok:
                h, w = frame.shape[:2]
                longest = max(w, h)
                if longest > 384:
                    scale = 384 / longest
                    frame = cv2.resize(
                        frame,
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok_enc:
                    (DOCS_DIR / "samples" / poster_name).write_bytes(buf.tobytes())

            samples_meta.append(
                {
                    "name": video_path.name,
                    "url": f"samples/{video_path.name}",
                    "posterUrl": f"samples/{poster_name}",
                }
            )
    return samples_meta


def main():
    size = export_model(MODEL_PATH, FT_PATH, DOCS_DIR / "model" / "model2.json")
    samples = export_assets()
    manifest = {
        "modelUrl": "model/model2.json",
        "maxWidth": 480,
        "detector": {
            "scale_step": 1.25,
            "step_base_pixels": 2.0,
            "min_window_pixels": 32,
            "nms_iou_threshold": 0.3,
            "nested_iou_threshold": 0.75,
            "min_neighbors": 2,
            "box_scale": 1.0,
            "roi_refresh_interval": 6,
        },
        "samples": samples,
    }
    (DOCS_DIR / "config.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported model ({size / 1024:.1f} KB) and {len(samples)} samples to {DOCS_DIR}")


if __name__ == "__main__":
    main()
