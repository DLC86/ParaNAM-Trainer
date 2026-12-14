// SPDX-License-Identifier: GPL-3.0-only
// One Adam or AdamW update of a float32 parameter vector in a single pass, with the same float operations, in the
// same order and precision, as optimize() in paranam/fast_cpu_training.py does with NumPy, so the results are
// identical bit for bit. Multiply-adds must stay two roundings: no contraction into FMA in this file. Each case has
// its own loop over non-aliased vectors so the compiler vectorizes it (lane-wise IEEE operations, same results).
#include <cmath>
#include <cstddef>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#ifdef _WIN32
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C" __attribute__((visibility("default")))
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define RESTRICT __restrict
#else
#define RESTRICT __restrict__
#endif

namespace {
struct Step { double scale; float scale32, decay, shrink, step_size, bias2; };

// MODE 0: plain Adam, 1: Adam with L2 decay (g + decay*w), 2: AdamW (w *= shrink first).
// WIDE: NumPy computes the clipped gradient and the moment updates in float64 (NumPy 2 promotes float32 * float64
// scalar); otherwise everything is float32.
template <int MODE, bool WIDE>
void update(float* RESTRICT w, const float* RESTRICT g, float* RESTRICT m, float* RESTRICT v, size_t n, Step s) {
    for (size_t i = 0; i < n; i++) {
        float wi = w[i];
        if (MODE == 2) wi = wi * s.shrink;
        float mi = m[i] * 0.9f, vi = v[i] * 0.999f;
        if (WIDE) {
            double gi = double(g[i]) * s.scale;
            if (MODE == 1) gi = gi + double(s.decay * wi);
            mi = float(double(mi) + 0.1 * gi);
            vi = float(double(vi) + (0.001 * gi) * gi);
        } else {
            float gi = g[i] * s.scale32;
            if (MODE == 1) gi = gi + s.decay * wi;
            mi = mi + 0.1f * gi;
            vi = vi + (0.001f * gi) * gi;
        }
        m[i] = mi;
        v[i] = vi;
        w[i] = wi - (s.step_size * mi) / (std::sqrt(vi / s.bias2) + 1e-8f);
    }
}
}

// scale: the gradient clipping factor (1 without clipping). step_size = lr / (1 - 0.9^t) and bias2 = 1 - 0.999^t,
// shrink = 1 - lr*decay and decay itself, all rounded to float32 by the caller as NumPy rounds them.
PUBLIC void adam_update(float* w, const float* g, float* m, float* v, size_t n, double scale, int wide, int mode,
                        float decay, float shrink, float step_size, float bias2) {
    const Step s{scale, float(scale), decay, shrink, step_size, bias2};
    switch (mode * 2 + (wide ? 1 : 0)) {
        case 0: update<0, false>(w, g, m, v, n, s); break;
        case 1: update<0, true>(w, g, m, v, n, s); break;
        case 2: update<1, false>(w, g, m, v, n, s); break;
        case 3: update<1, true>(w, g, m, v, n, s); break;
        case 4: update<2, false>(w, g, m, v, n, s); break;
        default: update<2, true>(w, g, m, v, n, s); break;
    }
}
