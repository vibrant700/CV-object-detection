"""用仓库内的级联模型检测浏览器提交的视频帧。"""

import argparse
from functools import lru_cache
from io import BytesIO
import json
import math
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
from flask import Flask, abort, jsonify, request, send_file, url_for
import numpy as np
from PIL import Image
from werkzeug.exceptions import HTTPException
from werkzeug.serving import WSGIRequestHandler

from .. import detect, detect_cpp


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "demo.json"
VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".ogv": "video/ogg",
}


class DemoRequestHandler(WSGIRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_request(self, code="-", size="-"):
        if self.path == "/api/detect" and str(code) in {"200", "429"}:
            return
        super().log_request(code, size)


def _load_detector(config):
    paths = config["paths"]
    model_path = ROOT / paths["output_model"]
    feature_path = ROOT / paths["feature_table"]
    for path in (model_path, feature_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少模型或特征文件 {path}")

    cascade = detect.load_cascade(model_path)
    if not cascade["stages"]:
        raise ValueError(f"模型没有可用的级联层 {model_path}")

    detector_config = dict(config["detector"], feature_table_path=str(feature_path))
    scale_step = float(detector_config.get("scale_step", 1.25))
    min_window = int(detector_config.get("min_window_pixels", cascade["base_size"]))
    if not math.isfinite(scale_step) or scale_step <= 1 or min_window < 1:
        raise ValueError("scale_step 必须大于 1，min_window_pixels 必须为正整数")

    backend = detector_config.get("backend", "auto")
    if backend not in {"auto", "cpp", "numpy"}:
        raise ValueError("backend 可选 auto、cpp、numpy")
    if backend != "numpy":
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        try:
            detect_cpp._load_lib()
            backend = "cpp"
        except (OSError, AttributeError):
            if backend == "cpp":
                raise
            backend = "numpy"
    detector_config["backend"] = backend
    return model_path.name, cascade, detector_config


@lru_cache(maxsize=32)
def _poster(path, modified_ns):
    """逐次修改视频会让封面使用新的缓存键。"""
    video = cv2.VideoCapture(str(path))
    try:
        ok, frame = video.read()
    finally:
        video.release()
    if not ok:
        return None

    height, width = frame.shape[:2]
    longest_side = max(width, height)
    if longest_side > 384:
        scale = 384 / longest_side
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    encoded, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return data.tobytes() if encoded else None


def _decode_frame(data, max_side):
    buf = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("无法解码 JPEG 视频帧")
    height, width = image.shape[:2]
    if height * width > 16_000_000:
        raise ValueError("帧像素超过上限")
    longest = max(width, height)
    if longest > max_side:
        scale = max_side / longest
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
    return image


def _normalized_boxes(boxes, width, height):
    normalized = []
    for x, y, box_width, box_height, score in boxes:
        left = max(0.0, float(x))
        top = max(0.0, float(y))
        right = min(width, float(x + box_width))
        bottom = min(height, float(y + box_height))
        if right > left and bottom > top and math.isfinite(score):
            normalized.append({
                "x": left / width,
                "y": top / height,
                "width": (right - left) / width,
                "height": (bottom - top) / height,
                "score": float(score),
            })
    return normalized


def _merge_rois(boxes, width, height, pad_scale=1.45):
    """将上一帧人脸框适度外扩并合并重叠区域，供中间帧局部扫描。"""
    rois = []
    for x, y, bw, bh, _ in boxes:
        cx, cy = x + bw * 0.5, y + bh * 0.5
        nw, nh = bw * pad_scale, bh * pad_scale
        x1 = max(0, int(math.floor(cx - nw * 0.5)))
        y1 = max(0, int(math.floor(cy - nh * 0.5)))
        x2 = min(width, int(math.ceil(cx + nw * 0.5)))
        y2 = min(height, int(math.ceil(cy + nh * 0.5)))
        if x2 > x1 and y2 > y1:
            rois.append([x1, y1, x2, y2])

    merged = []
    for roi in rois:
        placed = False
        for cur in merged:
            if roi[0] <= cur[2] and roi[2] >= cur[0] and roi[1] <= cur[3] and roi[3] >= cur[1]:
                cur[0] = min(cur[0], roi[0])
                cur[1] = min(cur[1], roi[1])
                cur[2] = max(cur[2], roi[2])
                cur[3] = max(cur[3], roi[3])
                placed = True
                break
        if not placed:
            merged.append(roi)
    return merged


def _detect_with_roi(image, cascade, detector_config, roi_state, refresh_interval):
    """周期性全图刷新 + 中间帧 ROI 局部扫描，降低视频逐帧检测耗时。"""
    now = perf_counter()
    need_full = (
        refresh_interval <= 1
        or not roi_state["boxes"]
        or roi_state["shape"] != image.shape
        or roi_state["frames_since_full"] >= refresh_interval - 1
        or (now - roi_state["last_time"]) > 1.0
    )
    if need_full:
        boxes = detect.detect_image(image, cascade, detector_config)
        roi_state["boxes"] = boxes
        roi_state["shape"] = image.shape
        roi_state["frames_since_full"] = 0
        roi_state["last_time"] = now
        return boxes

    height, width = image.shape[:2]
    prev_count = len(roi_state["boxes"])
    boxes = []
    for x1, y1, x2, y2 in _merge_rois(roi_state["boxes"], width, height):
        sub = image[y1:y2, x1:x2]
        for bx, by, bw, bh, score in detect.detect_image(sub, cascade, detector_config):
            boxes.append((bx + x1, by + y1, bw, bh, score))

    roi_state["boxes"] = boxes
    roi_state["last_time"] = now
    roi_state["frames_since_full"] = (
        refresh_interval if len(boxes) < prev_count else roi_state["frames_since_full"] + 1
    )
    return boxes


def create_app(config_path=DEFAULT_CONFIG):
    with (ROOT / config_path).open(encoding="utf-8") as file:
        config = json.load(file)

    model_name, cascade, detector_config = _load_detector(config)
    video_dir = (ROOT / config["paths"]["sample_videos"]).resolve()
    max_side = int(config["demo"]["max_input_width"])
    roi_refresh_interval = max(1, int(config["demo"].get("roi_refresh_interval", 1)))
    if not 24 <= max_side <= 1920:
        raise ValueError("max_input_width 须在 24 至 1920 像素之间")

    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
        TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"],
    )
    detector_lock = Lock()
    roi_state = {"boxes": [], "shape": None, "frames_since_full": 0, "last_time": 0.0}

    def is_sample(path):
        return (
            path.suffix.lower() in VIDEO_TYPES
            and path.is_file()
            and path.resolve().parent == video_dir
        )

    def sample_path(name):
        path = video_dir / name
        if path.name == name and is_sample(path):
            return path
        abort(404, "找不到示例视频")

    @app.errorhandler(HTTPException)
    def http_error(error):
        if not request.path.startswith("/api/"):
            return error
        response = error.get_response()
        response.set_data(app.json.dumps({"error": error.description}))
        response.content_type = "application/json"
        return response

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/info")
    def info():
        samples = []
        if video_dir.is_dir():
            for path in sorted(video_dir.iterdir(), key=lambda item: item.name.casefold()):
                if is_sample(path):
                    samples.append({
                        "name": path.name,
                        "url": url_for("sample_video", name=path.name),
                        "posterUrl": url_for("sample_poster", name=path.name),
                    })
        return jsonify(
            model=model_name,
            stages=len(cascade["stages"]),
            backend=detector_config["backend"],
            maxWidth=max_side,
            samples=samples,
        )

    @app.get("/api/video/<name>")
    def sample_video(name):
        path = sample_path(name)
        return send_file(path, mimetype=VIDEO_TYPES[path.suffix.lower()], conditional=True)

    @app.get("/api/poster/<name>")
    def sample_poster(name):
        path = sample_path(name)
        poster = _poster(path, path.stat().st_mtime_ns)
        if poster is None:
            abort(404, "无法读取视频封面")
        return send_file(BytesIO(poster), mimetype="image/jpeg", max_age=300)

    @app.post("/api/detect")
    def detect_frame():
        if request.mimetype != "image/jpeg":
            abort(415, "请发送 JPEG 视频帧")
        try:
            image = _decode_frame(request.get_data(cache=False), max_side)
        except (OSError, ValueError, Image.DecompressionBombError):
            abort(400, "无法读取 JPEG 视频帧")

        if not detector_lock.acquire(blocking=False):
            abort(429, "检测器正在处理上一帧")
        start = perf_counter()
        try:
            boxes = _detect_with_roi(
                image, cascade, detector_config, roi_state, roi_refresh_interval
            )
        finally:
            detector_lock.release()
        height, width = image.shape
        return jsonify(
            boxes=_normalized_boxes(boxes, width, height),
            latencyMs=round((perf_counter() - start) * 1000, 1),
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        app = create_app(args.config)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    app.run(host="127.0.0.1", port=args.port, threaded=True, request_handler=DemoRequestHandler)


if __name__ == "__main__":
    main()
