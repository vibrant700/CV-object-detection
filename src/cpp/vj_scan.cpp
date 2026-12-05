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
    const int32_t* rects = c->rects.data();
    const int32_t* signs = c->signs.data();
    const int32_t* counts = c->counts.data();
    const int32_t* pol = c->pol.data();
    const float* thr = c->thr.data();
    const float* alpha = c->alpha.data();
    const int32_t* offsets = c->offsets.data();
    const double* stage_thr = c->stage_thr.data();
    const int stage_count = c->stage_count;

    long long total_surv = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : total_surv)
    for (int ty = 0; ty < n_y; ++ty) {
        for (int tx = 0; tx < n_x; ++tx) {
            const int idx = ty * n_x + tx;
            const int wy = ty * step;
            const int wx = tx * step;
            const int hy = wy + base_size;
            const int hx = wx + base_size;

            const int64_t p00 = static_cast<int64_t>(wy) * stride + wx;
            const int64_t p01 = static_cast<int64_t>(wy) * stride + hx;
            const int64_t p10 = static_cast<int64_t>(hy) * stride + wx;
            const int64_t p11 = static_cast<int64_t>(hy) * stride + hx;

            const int64_t sum = static_cast<int64_t>(integral[p11])
                              - integral[p01] - integral[p10] + integral[p00];
            const double sq = squared[p11] - squared[p01]
                            - squared[p10] + squared[p00];
            const double variance = static_cast<double>(area) * sq
                                  - static_cast<double>(sum) * static_cast<double>(sum);
            const double stdv = variance > 0.0
                ? std::sqrt(variance) / static_cast<double>(area)
                : 0.0;

            float last_score = 0.0f;
            bool rejected = false;
            for (int st = 0; st < stage_count; ++st) {
                float stage_score = 0.0f;
                const int begin = offsets[st];
                const int end = offsets[st + 1];
                for (int k = begin; k < end; ++k) {
                    const int32_t* R = rects + static_cast<int64_t>(k) * 16;
                    const int32_t* SG = signs + static_cast<int64_t>(k) * 4;
                    int64_t value = 0;
                    for (int r = 0; r < counts[k]; ++r) {
                        const int x1 = wx + R[r * 4 + 0];
                        const int y1 = wy + R[r * 4 + 1];
                        const int x2 = wx + R[r * 4 + 2];
                        const int y2 = wy + R[r * 4 + 3];
                        const int64_t rect_sum =
                            static_cast<int64_t>(integral[static_cast<int64_t>(y2) * stride + x2])
                            - integral[static_cast<int64_t>(y1) * stride + x2]
                            - integral[static_cast<int64_t>(y2) * stride + x1]
                            + integral[static_cast<int64_t>(y1) * stride + x1];
                        value += static_cast<int64_t>(SG[r]) * rect_sum;
                    }
                    float norm = 0.0f;
                    if (stdv > 0.0) {
                        norm = static_cast<float>(static_cast<double>(value) / stdv);
                    }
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
