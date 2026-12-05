"""C++ backend for detect.scan_image.

The image pyramid and integral images stay in Python (PIL resize + cv2.integral2,
bit-identical to feature.integral_images); only the per-window cascade evaluation
runs in C++. Build the shared library with scripts/build_cpp_backend.py, then
select it with detector config "backend": "cpp".
"""
import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import feature

_DLL_NAME = "vj_scan.dll" if os.name == "nt" else "vj_scan.so"
_DLL_PATH = Path(__file__).resolve().parent / "cpp" / _DLL_NAME
_LIB = None
_BACKEND_CACHE = {}


@dataclass
class ScanResult:
    boxes: list
    windows_scanned: int


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(
            f"{_DLL_PATH} not found; run python scripts/build_cpp_backend.py"
        )
    lib = ctypes.CDLL(str(_DLL_PATH))
    int32_p = ctypes.POINTER(ctypes.c_int32)
    float_p = ctypes.POINTER(ctypes.c_float)
    double_p = ctypes.POINTER(ctypes.c_double)
    lib.vj_create.argtypes = [
        int32_p, int32_p, int32_p, int32_p, float_p, float_p,
        int32_p, double_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.vj_create.restype = ctypes.c_void_p
    lib.vj_scan_scale.argtypes = [
        ctypes.c_void_p, int32_p, double_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), float_p,
    ]
    lib.vj_scan_scale.restype = ctypes.c_int
    lib.vj_destroy.argtypes = [ctypes.c_void_p]
    lib.vj_destroy.restype = None
    _LIB = lib
    return lib


def _flatten(cascade, feature_table):
    ids = np.concatenate(
        [np.asarray(stage["feature_ids"], dtype=np.intp)
         for stage in cascade["stages"]]
    )
    rects = np.ascontiguousarray(feature_table._rects[ids], dtype=np.int32).reshape(-1)
    signs_2d = np.ascontiguousarray(feature_table._signs[ids], dtype=np.int32)
    counts = np.ascontiguousarray((signs_2d != 0).sum(axis=1), dtype=np.int32)
    signs = signs_2d.reshape(-1)
    polarities = np.ascontiguousarray(
        np.concatenate([np.asarray(s["polarities"], dtype=np.int32)
                        for s in cascade["stages"]])
    )
    thresholds = np.ascontiguousarray(
        np.concatenate([np.asarray(s["thresholds"], dtype=np.float32)
                        for s in cascade["stages"]])
    )
    alphas = np.ascontiguousarray(
        np.concatenate([np.asarray(s["alphas"], dtype=np.float32)
                        for s in cascade["stages"]])
    )
    offsets = np.zeros(len(cascade["stages"]) + 1, dtype=np.int32)
    for index, stage in enumerate(cascade["stages"]):
        offsets[index + 1] = offsets[index] + len(stage["feature_ids"])
    stage_thresholds = np.ascontiguousarray(
        [float(s["stage_threshold"]) for s in cascade["stages"]], dtype=np.float64
    )
    return rects, signs, counts, polarities, thresholds, alphas, offsets, stage_thresholds


def _build_backend(cascade, feature_table_path):
    lib = _load_lib()
    feature_table = feature.load_feature_table(feature_table_path)
    arrays = _flatten(cascade, feature_table)
    handle = lib.vj_create(
        arrays[0].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arrays[1].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arrays[2].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arrays[3].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arrays[4].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arrays[5].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arrays[6].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        arrays[7].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(arrays[4]), len(arrays[7]),
    )
    if not handle:
        raise MemoryError("vj_create failed")
    return {"lib": lib, "handle": handle}


def _get_backend(cascade, feature_table_path):
    stages = cascade["stages"]
    # Content key, not id(): process-pool workers receive a fresh cascade copy per task.
    key = (
        str(Path(feature_table_path).resolve()),
        int(cascade["base_size"]),
        tuple(len(stage["feature_ids"]) for stage in stages),
        hash(tuple(int(x) for stage in stages for x in stage["feature_ids"])),
        hash(np.concatenate([np.asarray(s["thresholds"], np.float32) for s in stages]).tobytes()),
        hash(np.concatenate([np.asarray(s["alphas"], np.float32) for s in stages]).tobytes()),
        hash(np.asarray([float(s["stage_threshold"]) for s in stages], np.float64).tobytes()),
    )
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        backend = _build_backend(cascade, feature_table_path)
        _BACKEND_CACHE[key] = backend
    return backend


def scan_image_cpp(image, cascade, config):
    """Same semantics as detect.scan_image, with C++ window evaluation."""
    backend = _get_backend(cascade, config["feature_table_path"])
    lib = backend["lib"]
    handle = backend["handle"]

    base_size = int(cascade["base_size"])
    height, width = image.shape[:2]
    scale_step = float(config.get("scale_step", 1.25))
    step = max(1, int(round(float(config.get("step_base_pixels", 2.0))))
    )
    min_window = int(config.get("min_window_pixels", base_size))
    max_side = min(
        height, width, int(config.get("max_window_pixels", min(height, width)))
    )
    scales = []
    scale = min_window / float(base_size)
    while int(round(base_size * scale)) <= max_side:
        scales.append(scale)
        scale *= scale_step

    pil_src = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L")
    boxes = []
    windows_scanned = 0
    int32_p = ctypes.POINTER(ctypes.c_int32)
    double_p = ctypes.POINTER(ctypes.c_double)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    float_p = ctypes.POINTER(ctypes.c_float)

    for s in scales:
        scaled_h = int(round(height / s))
        scaled_w = int(round(width / s))
        pyr_img = np.asarray(
            pil_src.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        if pyr_img.size * 255 > np.iinfo(np.int32).max:
            raise OverflowError(
                "integral exceeds int32; the C++ backend supports up to ~1080p"
            )
        integral, squared = cv2.integral2(
            pyr_img, sdepth=cv2.CV_32S, sqdepth=cv2.CV_64F
        )
        n_y = (scaled_h - base_size) // step + 1 if scaled_h >= base_size else 0
        n_x = (scaled_w - base_size) // step + 1 if scaled_w >= base_size else 0
        windows_scanned += n_y * n_x
        if n_y == 0 or n_x == 0:
            continue

        integral = np.ascontiguousarray(integral, dtype=np.int32)
        squared = np.ascontiguousarray(squared, dtype=np.float64)
        survived = np.zeros(n_y * n_x, dtype=np.uint8)
        scores = np.zeros(n_y * n_x, dtype=np.float32)
        lib.vj_scan_scale(
            handle,
            integral.ctypes.data_as(int32_p),
            squared.ctypes.data_as(double_p),
            integral.shape[1], n_y, n_x, step, base_size,
            survived.ctypes.data_as(uint8_p),
            scores.ctypes.data_as(float_p),
        )

        orig_win = int(round(base_size * s))
        for idx in np.flatnonzero(survived):
            y = (int(idx) // n_x) * step
            x = (int(idx) % n_x) * step
            boxes.append(
                (
                    int(round(x * s)),
                    int(round(y * s)),
                    orig_win,
                    orig_win,
                    float(scores[idx]),
                )
            )

    return ScanResult(boxes=boxes, windows_scanned=windows_scanned)
