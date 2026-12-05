// SPDX-License-Identifier: GPL-3.0-only
// Native A2 training kernels from Mike Oliphant's nam-cpu-trainer.
#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>
#include <vector>
#include "AudioFFT.h"
#include "NAM.h"

#ifdef _WIN32
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct GradientBlock { float* weights; float* gradient; size_t length; };

struct Kernel : cpugrad::TrainingContextT<float> {
    std::unique_ptr<cpugrad::BackpropModelT<float, 1, 1>> model;
    cpugrad::BatchBufferArenaT<float> arena;
    std::vector<GradientBlock> blocks;
    std::vector<float> serialized;
    NeuralAudio::ChannelBufferDynamic<float, 1> x, y, dy;
    bool ready = false;

    Kernel(std::unique_ptr<cpugrad::BackpropModelT<float, 1, 1>> net, size_t frames)
        : model(std::move(net)), arena(model->GetMaxScratchBufferSize(frames)),
          serialized(model->GetNumWeights()) {
        model->SetTrainingContext(this);
        arena.GetBuffer<1>(x, frames + model->GetReceptiveField());
        arena.GetBuffer<1>(y, frames);
        arena.GetBuffer<1>(dy, frames);
    }

    cpugrad::BatchBufferArenaT<float>& GetBufferArena() override { return arena; }
    void AddWeightGradient(float* w, float* dw, size_t count) override {
        blocks.push_back({w, dw, count});
    }
};

template<int C>
Kernel* make(size_t frames, float scale) {
    auto net = std::make_unique<A2BackpropT<float, 1, C, A2KernelSizes, A2Dilations>>();
    net->SetHeadScale(scale);
    return new Kernel(std::move(net), frames);
}
}

PUBLIC Kernel* a2_create(int channels, int frames, float scale) noexcept {
    try {
        if (frames < 1 || !std::isfinite(scale)) return nullptr;
        if (channels == 3) return make<3>(frames, scale);
        if (channels == 8) return make<8>(frames, scale);
    } catch (...) {}
    return nullptr;
}
PUBLIC void a2_destroy(Kernel* k) { delete k; }
PUBLIC size_t a2_count(Kernel* k) { return k->serialized.size(); }

PUBLIC int a2_forward(Kernel* k, const float* weights, const float* input, float* output) noexcept {
    try {
        k->ready = false;
        std::copy_n(weights, k->serialized.size(), k->serialized.begin());
        auto it = k->serialized.begin();
        k->model->SetWeights(it);
        std::copy_n(input, k->x.GetNumCols(), k->x.GetData());
        k->y.SetZero();
        k->model->Forward(k->x, k->y);
        std::copy_n(k->y.GetData(), k->y.GetNumCols(), output);
        k->ready = true;
        return 0;
    } catch (...) { return -1; }
}

PUBLIC int a2_backward(Kernel* k, const float* error, float* result) noexcept {
    try {
        if (!k->ready) return -1;
        k->ready = false;
        for (auto block : k->blocks) std::fill_n(block.gradient, block.length, 0.f);
        std::copy_n(error, k->dy.GetNumCols(), k->dy.GetData());
        k->model->Backward(k->x, k->dy, k->x); // A2 does not compute an audio input gradient.
        // Use the model's serializer for filter tap and channel order. The
        // next forward always supplies fresh (potentially conditioned) weights.
        for (auto block : k->blocks) std::copy_n(block.gradient, block.length, block.weights);
        auto it = k->serialized.begin();
        k->model->GetWeights(it);
        std::copy(k->serialized.begin(), k->serialized.end(), result);
        return 0;
    } catch (...) { return -1; }
}

// Batch MRSTFT gradient, the same math as paranam/fast_cpu_loss.py. Spectral
// convergence uses norms over the whole batch, so each window runs in two
// calls: mrstft_forward keeps its spectra and returns its share of the norms,
// mrstft_backward adds its gradient once Python has summed them. Windows are
// independent objects, so Python's worker threads run them in parallel.
namespace {
constexpr size_t kResolutions[3][3] = {{1024, 120, 600}, {2048, 240, 1200}, {512, 50, 240}};

struct Resolution {
    size_t fft, hop, pad, count, bins;
    std::vector<float> window, scaled, padded, frame, re, im, spectrumRe, spectrumIm, goal, centered;
    audiofft::AudioFFT engine;

    Resolution(size_t samples, size_t n, size_t step, size_t length)
        // Frames: (samples + 2 * pad - n) / step + 1, and 2 * pad == n.
        : fft(n), hop(step), pad(n / 2), count(samples / step + 1), bins(n / 2 + 1),
          window(n, 0.f), scaled(n), padded(samples + n), frame(n), re(n / 2 + 1), im(n / 2 + 1),
          spectrumRe(count * bins), spectrumIm(count * bins), goal(count * bins), centered(samples + n) {
        const double pi = 3.14159265358979323846;
        size_t left = (n - length) / 2;
        for (size_t i = 0; i < length; i++)
            window[left + i] = static_cast<float>(.5 - .5 * std::cos(2 * pi * double(i) / double(length)));
        for (size_t i = 0; i < n; i++) scaled[i] = window[i] * static_cast<float>(n / 2);
        engine.init(n);
    }

    // Reflect padding as numpy.pad(mode="reflect").
    void Pad(const float* x, size_t samples) {
        std::copy_n(x, samples, padded.data() + pad);
        for (size_t i = 0; i < pad; i++) {
            padded[i] = x[pad - i];
            padded[pad + samples + i] = x[samples - 2 - i];
        }
    }

    void Transform(size_t f) {
        const float* start = padded.data() + f * hop;
        for (size_t k = 0; k < fft; k++) frame[k] = start[k] * window[k];
        engine.fft(frame.data(), re.data(), im.data());
    }

    void Forward(const float* pred, const float* target, size_t samples, double* sums) {
        Pad(target, samples);
        for (size_t f = 0; f < count; f++) {
            Transform(f);
            for (size_t b = 0; b < bins; b++)
                goal[f * bins + b] = std::max(std::sqrt(re[b] * re[b] + im[b] * im[b]), 1e-4f);
        }
        Pad(pred, samples);
        double error = 0, energy = 0;
        for (size_t f = 0; f < count; f++) {
            Transform(f);
            for (size_t b = 0; b < bins; b++) {
                size_t i = f * bins + b;
                spectrumRe[i] = re[b];
                spectrumIm[i] = im[b];
                float magnitude = std::sqrt(std::max(re[b] * re[b] + im[b] * im[b], 1e-8f));
                float difference = magnitude - goal[i];
                error += double(difference) * difference;
                energy += double(goal[i]) * goal[i];
            }
        }
        sums[0] = error;
        sums[1] = energy;
    }

    void Backward(double norm, double goalNorm, double size, float* grad, size_t samples) {
        std::fill(centered.begin(), centered.end(), 0.f);
        const float inverseSize = static_cast<float>(1 / size);
        const float convergence = norm ? static_cast<float>(1 / (norm * goalNorm)) : 0.f;
        for (size_t f = 0; f < count; f++) {
            for (size_t b = 0; b < bins; b++) {
                size_t i = f * bins + b;
                float energy = spectrumRe[i] * spectrumRe[i] + spectrumIm[i] * spectrumIm[i];
                float magnitude = std::sqrt(std::max(energy, 1e-8f));
                float difference = magnitude - goal[i];
                float derivative = float((difference > 0) - (difference < 0)) / magnitude * inverseSize;
                if (norm) derivative += difference * convergence;
                derivative = energy < 1e-8f ? 0.f : derivative / magnitude;
                // A one-sided real DFT has one DC/Nyquist term and pairs elsewhere.
                float pair = (b == 0 || b == bins - 1) ? 2.f : 1.f;
                re[b] = spectrumRe[i] * derivative * pair;
                im[b] = spectrumIm[i] * derivative * pair;
            }
            engine.ifft(frame.data(), re.data(), im.data());
            float* out = centered.data() + f * hop;
            for (size_t k = 0; k < fft; k++) out[k] += frame[k] * scaled[k];
        }
        for (size_t i = 0; i < samples; i++) grad[i] += centered[pad + i];
        for (size_t j = 0; j < pad; j++) {
            grad[1 + j] += centered[pad - 1 - j];
            grad[samples - pad - 1 + j] += centered[samples + 2 * pad - 1 - j];
        }
    }
};

struct Spectral {
    size_t samples;
    std::vector<std::unique_ptr<Resolution>> resolutions;
};
}

PUBLIC Spectral* mrstft_create(int samples) noexcept {
    try {
        if (samples <= 1024) return nullptr;
        auto s = new Spectral{size_t(samples), {}};
        for (auto& r : kResolutions)
            s->resolutions.push_back(std::make_unique<Resolution>(size_t(samples), r[0], r[1], r[2]));
        return s;
    } catch (...) { return nullptr; }
}
PUBLIC void mrstft_destroy(Spectral* s) { delete s; }

// sums: error and target energy per resolution (6 doubles).
PUBLIC int mrstft_forward(Spectral* s, const float* pred, const float* target, double* sums) noexcept {
    try {
        for (size_t r = 0; r < s->resolutions.size(); r++)
            s->resolutions[r]->Forward(pred, target, s->samples, sums + 2 * r);
        return 0;
    } catch (...) { return -1; }
}

// norms: error and target norms per resolution (6 doubles); sizes: the batch
// element count per resolution. Adds the unaveraged gradient to grad.
PUBLIC int mrstft_backward(Spectral* s, const double* norms, const double* sizes, float* grad) noexcept {
    try {
        for (size_t r = 0; r < s->resolutions.size(); r++)
            s->resolutions[r]->Backward(norms[2 * r], norms[2 * r + 1], sizes[r], grad, s->samples);
        return 0;
    } catch (...) { return -1; }
}
PUBLIC int mrstft_count(Spectral* s, int resolution) { return int(s->resolutions[resolution]->count * s->resolutions[resolution]->bins); }
