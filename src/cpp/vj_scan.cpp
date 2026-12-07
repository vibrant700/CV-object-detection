// Minimal C ABI wrapper for the cascade window scan.
//
// Python builds the image pyramid and integral images (PIL resize + cv2.integral2,
// which are bit-identical to feature.integral_images), then calls this function
// once per scale. This file only contains the per-window cascade evaluation.
//
// Build: python scripts/build_cpp_backend.py
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

#if defined(_WIN32)
#define VJ_API __declspec(dllexport)
#else
#define VJ_API __attribute__((visibility("default")))
#endif

struct VjCascade {
    int weak_count;
    int stage_count;
    std::vector<int32_t> rects;    // weak_count * 4 rects * 4 coords
    std::vector<int32_t> signs;    // weak_count * 4
    std::vector<int32_t> counts;   // weak_count
    std::vector<int32_t> pol;      // weak_count
    std::vector<float> thr;        // weak_count
    std::vector<float> alpha;      // weak_count
    std::vector<int32_t> offsets;  // stage_count + 1
    std::vector<double> stage_thr; // stage_count
};

extern "C" VJ_API void* vj_create(
    const int32_t* rects,
    const int32_t* signs,
    const int32_t* counts,
    const int32_t* pol,
    const float* thr,
    const float* alpha,
    const int32_t* offsets,
    const double* stage_thr,
    int weak_count,
    int stage_count) {
    VjCascade* c = new (std::nothrow) VjCascade();
    if (!c) return nullptr;
    try {
        c->weak_count = weak_count;
        c->stage_count = stage_count;
        c->rects.assign(rects, rects + static_cast<size_t>(weak_count) * 16);
        c->signs.assign(signs, signs + static_cast<size_t>(weak_count) * 4);
        c->counts.assign(counts, counts + weak_count);
        c->pol.assign(pol, pol + weak_count);
        c->thr.assign(thr, thr + weak_count);
        c->alpha.assign(alpha, alpha + weak_count);
        c->offsets.assign(offsets, offsets + stage_count + 1);
        c->stage_thr.assign(stage_thr, stage_thr + stage_count);
    } catch (...) {
        delete c;
        return nullptr;
    }
    return c;
}

extern "C" VJ_API int vj_scan_scale(
    void* handle,
    const int32_t* integral,
    const double* squared,
    int stride,
    int n_y,
    int n_x,
    int step,
    int base_size,
    uint8_t* survived,
    float* scores) {
    const VjCascade* c = static_cast<const VjCascade*>(handle);
    if (!c || n_y <= 0 || n_x <= 0) return 0;

    const int area = base_size * base_size;
    const double d_area = static_cast<double>(area);
    const int weak_count = c->weak_count;
    const int32_t* rects = c->rects.data();
    const int32_t* signs = c->signs.data();
    const int32_t* counts = c->counts.data();
    const int32_t* pol = c->pol.data();
    const float* thr = c->thr.data();
    const float* alpha = c->alpha.data();
    const int32_t* offsets = c->offsets.data();
    const double* stage_thr = c->stage_thr.data();
    const int stage_count = c->stage_count;

    // 1. 预计算当前 stride 下每个特征矩形的 4 个积分图相对偏移，避免内层重复乘法
    std::vector<int64_t> rect_off(static_cast<size_t>(weak_count) * 16);
    for (int k = 0; k < weak_count; ++k) {
        const int32_t* R = rects + static_cast<size_t>(k) * 16;
        int64_t* O = rect_off.data() + static_cast<size_t>(k) * 16;
        const int rc = counts[k];
        for (int r = 0; r < rc; ++r) {
            const int64_t x1 = R[r * 4 + 0];
            const int64_t y1 = static_cast<int64_t>(R[r * 4 + 1]) * stride;
            const int64_t x2 = R[r * 4 + 2];
            const int64_t y2 = static_cast<int64_t>(R[r * 4 + 3]) * stride;
            O[r * 4 + 0] = y1 + x1;
            O[r * 4 + 1] = y1 + x2;
            O[r * 4 + 2] = y2 + x1;
            O[r * 4 + 3] = y2 + x2;
        }
    }
    const int64_t* rect_off_ptr = rect_off.data();
    const int64_t win_off01 = base_size;
    const int64_t win_off10 = static_cast<int64_t>(base_size) * stride;
    const int64_t win_off11 = win_off10 + base_size;

    // 2. 按行动态并行扫描，消除负载不均；跳过零方差纯色/旋转黑角窗口
    long long total_surv = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : total_surv)
    for (int ty = 0; ty < n_y; ++ty) {
        const int64_t row_base = static_cast<int64_t>(ty * step) * stride;
        const int idx_row = ty * n_x;
        for (int tx = 0; tx < n_x; ++tx) {
            const int64_t base = row_base + tx * step;
            const int32_t* iptr = integral + base;
            const double* sptr = squared + base;

            const int64_t sum = static_cast<int64_t>(iptr[win_off11])
                              - iptr[win_off01] - iptr[win_off10] + iptr[0];
            const double sq = sptr[win_off11] - sptr[win_off01]
                            - sptr[win_off10] + sptr[0];
            const double variance = d_area * sq
                                  - static_cast<double>(sum) * static_cast<double>(sum);
            if (variance <= 1e-6) {
                continue;
            }
            const double inv_stdv = d_area / std::sqrt(variance);

            float last_score = 0.0f;
            bool rejected = false;
            for (int st = 0; st < stage_count; ++st) {
                float stage_score = 0.0f;
                const int begin = offsets[st];
                const int end = offsets[st + 1];
                for (int k = begin; k < end; ++k) {
                    const int64_t* O = rect_off_ptr + static_cast<size_t>(k) * 16;
                    const int32_t* SG = signs + static_cast<size_t>(k) * 4;
                    const int rc = counts[k];
                    int64_t value = 0;
                    for (int r = 0; r < rc; ++r) {
                        const int64_t rect_sum =
                            static_cast<int64_t>(iptr[O[r * 4 + 3]])
                            - iptr[O[r * 4 + 1]]
                            - iptr[O[r * 4 + 2]]
                            + iptr[O[r * 4 + 0]];
                        value += static_cast<int64_t>(SG[r]) * rect_sum;
                    }
                    const float norm = static_cast<float>(static_cast<double>(value) * inv_stdv);
                    const float p = static_cast<float>(pol[k]);
                    if (p * norm < p * thr[k]) stage_score += alpha[k];
                }
                if (static_cast<double>(stage_score) < stage_thr[st]) {
                    rejected = true;
                    break;
                }
                last_score = stage_score;
            }
            if (!rejected) {
                const int idx = idx_row + tx;
                survived[idx] = 1;
                scores[idx] = last_score;
                ++total_surv;
            }
        }
    }
    return static_cast<int>(total_surv);
}

extern "C" VJ_API void vj_destroy(void* handle) {
    delete static_cast<VjCascade*>(handle);
}
