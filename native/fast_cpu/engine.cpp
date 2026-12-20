// SPDX-License-Identifier: GPL-3.0-only
// Native A2 training kernels from Mike Oliphant's nam-cpu-trainer.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <cstdint>
#include <list>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <tuple>
#include <vector>
#include "AudioFFT.h"
#include "pffft.h"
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
    void AddWeightGradient(float* w, float* dw, size_t count, float /*learningRateScale*/) override {
        blocks.push_back({w, dw, count});
    }
};

template<int C, template<typename, int> class Activation = cpugrad::LeakyReLUT>
Kernel* make(size_t frames, float scale) {
    auto net = std::make_unique<A2BackpropT<float, 1, C, A2KernelSizes, A2Dilations, Activation>>();
    net->SetHeadScale(scale);
    return new Kernel(std::move(net), frames);
}
}

PUBLIC Kernel* a2_create_activation(int channels, int frames, float scale, int fastTanh) noexcept {
    try {
        if (frames < 1 || !std::isfinite(scale)) return nullptr;
        if (channels == 3) return fastTanh ? make<3, cpugrad::FastTanhT>(frames, scale) : make<3>(frames, scale);
        if (channels == 8) return fastTanh ? make<8, cpugrad::FastTanhT>(frames, scale) : make<8>(frames, scale);
        if (channels == 16) return fastTanh ? make<16, cpugrad::FastTanhT>(frames, scale) : make<16>(frames, scale);
    } catch (...) {}
    return nullptr;
}
PUBLIC Kernel* a2_create(int channels, int frames, float scale) noexcept { return a2_create_activation(channels, frames, scale, 0); }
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
        if (output) std::copy_n(k->y.GetData(), k->y.GetNumCols(), output);
        k->ready = true;
        return 0;
    } catch (...) { return -1; }
}

PUBLIC int a2_backward(Kernel* k, const float* error, float* result) noexcept {
    try {
        if (!k->ready) return -1;
        k->ready = false;
        for (auto block : k->blocks) std::fill_n(block.gradient, block.length, 0.f);
        if (error != k->dy.GetData()) std::copy_n(error, k->dy.GetNumCols(), k->dy.GetData());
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

// A complete window's MSE step with no prediction or error crossing the ABI.
PUBLIC int a2_mse(Kernel* k, const float* weights, const float* input, const float* target,
                  float factor, float* gradient) noexcept {
    if (a2_forward(k, weights, input, nullptr)) return -1;
    for (size_t i = 0; i < k->y.GetNumCols(); ++i)
        k->dy.GetData()[i] = (k->y.GetData()[i] - target[i]) * factor;
    return a2_backward(k, k->dy.GetData(), gradient);
}

// Batch MRSTFT gradient, the same math as paranam/fast_cpu_loss.py. Spectral
// convergence uses norms over the whole batch, so each window runs in two
// calls: mrstft_forward keeps its spectra and returns its share of the norms,
// mrstft_backward adds its gradient once Python has summed them. Windows are
// independent objects, so Python's worker threads run them in parallel.
namespace {
constexpr size_t kResolutions[3][3] = {{1024, 120, 600}, {2048, 240, 1200}, {512, 50, 240}};

// Real FFT on split re/im bins 0..n/2 with a normalized inverse. AudioFFT
// (Ooura) computes in double precision; PFFFT is single-precision SIMD,
// faster but less accurate (as cpugrad describes its two backends).
class RealFft {
public:
    RealFft(size_t n, bool fast) : n(n) {
        if (fast) {
            setup = pffft_new_setup(int(n), PFFFT_REAL);
            if (!setup) throw std::invalid_argument("FFT size not supported by PFFFT");
            in = Allocate(n);
            out = Allocate(n);
            work = Allocate(n);
        } else {
            ooura.init(n);
        }
    }
    ~RealFft() {
        if (setup) pffft_destroy_setup(setup);
        for (float* b : {in, out, work}) pffft_aligned_free(b);
    }
    RealFft(const RealFft&) = delete;
    RealFft& operator=(const RealFft&) = delete;

    void Forward(const float* time, float* re, float* im) {
        if (!setup) return ooura.fft(time, re, im);
        std::copy_n(time, n, in);
        // Ordered output: interleaved bins 0..n/2-1, Nyquist in bin 0's imaginary slot.
        pffft_transform_ordered(setup, in, out, work, PFFFT_FORWARD);
        re[0] = out[0]; im[0] = 0.f;
        re[n / 2] = out[1]; im[n / 2] = 0.f;
        for (size_t k = 1; k < n / 2; k++) { re[k] = out[2 * k]; im[k] = out[2 * k + 1]; }
    }

    void Inverse(const float* re, const float* im, float* time) {
        if (!setup) return ooura.ifft(time, re, im);
        in[0] = re[0]; in[1] = re[n / 2];
        for (size_t k = 1; k < n / 2; k++) { in[2 * k] = re[k]; in[2 * k + 1] = im[k]; }
        pffft_transform_ordered(setup, in, out, work, PFFFT_BACKWARD);
        const float scale = 1.f / float(n);  // PFFFT's inverse is unnormalized
        for (size_t k = 0; k < n; k++) time[k] = out[k] * scale;
    }

private:
    float* Allocate(size_t count) {
        auto buffer = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
        if (!buffer) throw std::bad_alloc();
        return buffer;
    }

    size_t n;
    audiofft::AudioFFT ooura;
    PFFFT_Setup* setup = nullptr;
    float *in = nullptr, *out = nullptr, *work = nullptr;
};

struct Resolution {
    size_t fft, hop, pad, count, bins;
    std::vector<float> window, scaled, padded, frame, re, im, spectrumRe, spectrumIm, goal, centered;
    RealFft engine;
    float floorPower = 0.f;
    bool residual = false;
    std::vector<float> goalRe, goalIm, residualDiff;

    void EnableResidual() {
        goalRe.resize(goal.size());
        goalIm.resize(goal.size());
        residualDiff.resize(goal.size());
        residual = true;
    }

    Resolution(size_t samples, size_t n, size_t step, size_t length, bool fast)
        // Frames: (samples + 2 * pad - n) / step + 1, and 2 * pad == n.
        : fft(n), hop(step), pad(n / 2), count(samples / step + 1), bins(n / 2 + 1),
          window(n, 0.f), scaled(n), padded(samples + n), frame(n), re(n / 2 + 1), im(n / 2 + 1),
          spectrumRe(count * bins), spectrumIm(count * bins), goal(count * bins), centered(samples + n),
          engine(n, fast) {
        const double pi = 3.14159265358979323846;
        size_t left = (n - length) / 2;
        for (size_t i = 0; i < length; i++)
            window[left + i] = static_cast<float>(.5 - .5 * std::cos(2 * pi * double(i) / double(length)));
        for (size_t i = 0; i < n; i++) scaled[i] = window[i] * static_cast<float>(n / 2);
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
        engine.Forward(frame.data(), re.data(), im.data());
    }

    void PrepareTarget(const float* target, size_t samples) {
        Pad(target, samples);
        for (size_t f = 0; f < count; f++) {
            Transform(f);
            for (size_t b = 0; b < bins; b++) {
                const size_t i = f*bins+b;
                if (residual) {
                    goalRe[i] = re[b]; goalIm[i] = im[b];
                    goal[i] = float(std::sqrt(std::max(double(re[b])*re[b]+double(im[b])*im[b], 1e-8)));
                } else goal[i] = std::max(std::sqrt(re[b] * re[b] + im[b] * im[b]), 1e-4f);
            }
        }
    }

    void Forward(const float* pred, const float* target, size_t samples, double* sums) {
        Pad(pred, samples);
        if (residual) {
            for (size_t i = 0; i < samples; i++) padded[pad+i] -= target[i];
            for (size_t i = 0; i < pad; i++) {
                padded[i] = padded[2*pad-i];
                padded[pad+samples+i] = padded[pad+samples-2-i];
            }
        }
        double error = 0, energy = 0;
        for (size_t f = 0; f < count; f++) {
            Transform(f);
            for (size_t b = 0; b < bins; b++) {
                size_t i = f * bins + b;
                float difference;
                if (residual) {
                    // Algebraically |T+D|-|T|, without subtracting nearly
                    // identical magnitudes. Clamp consistently with MRSTFT.
                    const double tr = goalRe[i], ti = goalIm[i], dr = re[b], di = im[b];
                    const double pr = tr+dr, pi = ti+di;
                    const double pe = pr*pr+pi*pi, te = tr*tr+ti*ti;
                    const double pm = std::sqrt(std::max(pe, 1e-8)), tm = std::sqrt(std::max(te, 1e-8));
                    difference = residualDiff[i] = float(pe >= 1e-8 && te >= 1e-8
                        ? (2*(tr*dr+ti*di)+dr*dr+di*di)/(pm+tm) : pm-tm);
                    spectrumRe[i] = float(pr); spectrumIm[i] = float(pi);
                } else {
                    spectrumRe[i] = re[b];
                    spectrumIm[i] = im[b];
                    float magnitude = std::sqrt(std::max(re[b] * re[b] + im[b] * im[b], 1e-8f));
                    difference = magnitude - goal[i];
                }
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
                float difference = residual ? residualDiff[i] : magnitude - goal[i];
                float derivative = float((difference > 0) - (difference < 0)) / magnitude * inverseSize;
                if (floorPower > 0.f) {
                    const float power = magnitude * magnitude;
                    derivative *= power / (power + floorPower);
                }
                if (norm) derivative += difference * convergence;
                derivative = energy < 1e-8f ? 0.f : derivative / magnitude;
                // A one-sided real DFT has one DC/Nyquist term and pairs elsewhere.
                float pair = (b == 0 || b == bins - 1) ? 2.f : 1.f;
                re[b] = spectrumRe[i] * derivative * pair;
                im[b] = spectrumIm[i] * derivative * pair;
            }
            engine.Inverse(re.data(), im.data(), frame.data());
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

struct TargetEntry {
    std::vector<float> samples;
    std::vector<std::vector<float>> goals, real, imag;
    bool fast, residual;
    size_t bytes() const {
        size_t n = sizeof(TargetEntry) + samples.size()*sizeof(float);
        for (auto* values : {&goals, &real, &imag})
            for (auto& g : *values) n += sizeof(g)+g.size()*sizeof(float);
        return n;
    }
};

struct TargetCache {
    using Entry = std::shared_ptr<const TargetEntry>;
    using Node = std::pair<uint64_t, Entry>;
    using Iterator = std::list<Node>::iterator;
    const size_t budget;
    size_t used = 0, hits = 0, misses = 0;
    std::mutex mutex;
    std::list<Node> lru;
    std::unordered_map<uint64_t, Iterator> lookup;
    explicit TargetCache(size_t budget) : budget(budget) {}
    static uint64_t key(const float* target, size_t n, bool fast, bool residual) {
        uint64_t h = 14695981039346656037ull ^ (uint64_t(fast) | (uint64_t(residual)<<1));
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits; std::memcpy(&bits, target+i, sizeof(bits));
            h = (h ^ bits)*1099511628211ull;
        }
        return h;
    }
    void erase(Iterator i) {
        used -= i->second->bytes();
        lookup.erase(i->first);
        lru.erase(i);
    }
    Entry find(uint64_t hash, const float* samples, size_t n, bool fast, bool residual) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = lookup.find(hash);
        if (it != lookup.end()) {
            auto& e = it->second->second;
            if (e->fast == fast && e->residual == residual && e->samples.size() == n &&
                !std::memcmp(e->samples.data(), samples, n*sizeof(float))) {
                ++hits;
                lru.splice(lru.begin(), lru, it->second);
                return e;
            }
        }
        ++misses;
        return {};
    }
    void insert(uint64_t hash, Entry e) {
        std::lock_guard<std::mutex> lock(mutex);
        const size_t bytes = e->bytes();
        if (bytes > budget) return;
        auto found = lookup.find(hash);
        if (found != lookup.end()) erase(found->second);
        while (!lru.empty() && used > budget-bytes) erase(std::prev(lru.end()));
        lru.emplace_front(hash, std::move(e));
        try { lookup.emplace(hash, lru.begin()); }
        catch (...) { lru.pop_front(); throw; }
        used += bytes;
    }
};
using CacheHandle = std::shared_ptr<TargetCache>;

struct Spectral {
    size_t samples;
    std::vector<std::unique_ptr<Resolution>> resolutions;
    std::vector<float> lastTarget;
    bool fast = false, residual = false;
    CacheHandle cache;
};
}

// fast: 0 for AudioFFT (double precision), 1 for PFFFT (float32 SIMD).
PUBLIC Spectral* mrstft_create_floor(int samples, int fast, float floorDbfs) noexcept {
    try {
        if (samples <= 1024 || !std::isfinite(floorDbfs) || floorDbfs < -300.f || floorDbfs > 0.f) return nullptr;
        auto s = std::make_unique<Spectral>(Spectral{size_t(samples), {}});
        s->fast = fast != 0;
        for (auto& r : kResolutions) {
            auto resolution = std::make_unique<Resolution>(size_t(samples), r[0], r[1], r[2], fast != 0);
            if (floorDbfs > -300.f) {
                const double magnitude = r[2] * .25 * std::pow(10., double(floorDbfs) / 20.);
                resolution->floorPower = static_cast<float>(magnitude * magnitude);
            }
            s->resolutions.push_back(std::move(resolution));
        }
        return s.release();
    } catch (...) { return nullptr; }
}
PUBLIC Spectral* mrstft_create(int samples, int fast) noexcept { return mrstft_create_floor(samples, fast, -300.f); }
PUBLIC void mrstft_destroy(Spectral* s) { delete s; }
// Enable once, before the first forward. Older libraries retain normal FFT.
PUBLIC int mrstft_enable_residual(Spectral* s) noexcept {
    try {
        for (auto& r : s->resolutions) r->EnableResidual();
        s->residual = true;
        s->lastTarget.clear();
        return 0;
    } catch (...) {
        for (auto& r : s->resolutions) {
            r->residual = false;
            std::vector<float>().swap(r->goalRe);
            std::vector<float>().swap(r->goalIm);
            std::vector<float>().swap(r->residualDiff);
        }
        s->residual = false;
        s->lastTarget.clear();
        return -1;
    }
}
PUBLIC CacheHandle* mrstft_cache_create(size_t budget) noexcept {
    try { return new CacheHandle(std::make_shared<TargetCache>(budget)); }
    catch (...) { return nullptr; }
}
PUBLIC void mrstft_cache_destroy(CacheHandle* cache) { delete cache; }
PUBLIC void mrstft_set_cache(Spectral* s, CacheHandle* cache) { s->cache = cache ? *cache : CacheHandle{}; }
PUBLIC void mrstft_cache_stats(CacheHandle* cache, size_t* out) noexcept {
    try {
        auto& c = **cache;
        std::lock_guard<std::mutex> lock(c.mutex);
        out[0] = c.hits; out[1] = c.misses; out[2] = c.used; out[3] = c.lru.size();
    } catch (...) { std::fill_n(out, 4, size_t(0)); }
}

// sums: error and target energy per resolution (6 doubles).
PUBLIC int mrstft_forward(Spectral* s, const float* pred, const float* target, double* sums) noexcept {
    try {
        // Compare contents rather than pointers: training may reuse a target
        // buffer for a different window. Memory is one extra float per sample.
        const bool same = s->lastTarget.size() == s->samples &&
            std::memcmp(s->lastTarget.data(), target, s->samples * sizeof(float)) == 0;
        if (!same) {
            const uint64_t hash = s->cache ? TargetCache::key(target, s->samples, s->fast, s->residual) : 0;
            auto hit = s->cache ? s->cache->find(hash, target, s->samples, s->fast, s->residual) : TargetCache::Entry{};
            if (hit) {
                for (size_t r = 0; r < s->resolutions.size(); ++r) {
                    auto& resolution = *s->resolutions[r];
                    std::copy(hit->goals[r].begin(), hit->goals[r].end(), resolution.goal.begin());
                    if (s->residual) {
                        std::copy(hit->real[r].begin(), hit->real[r].end(), resolution.goalRe.begin());
                        std::copy(hit->imag[r].begin(), hit->imag[r].end(), resolution.goalIm.begin());
                    }
                }
            } else {
                for (auto& r : s->resolutions) r->PrepareTarget(target, s->samples);
                if (s->cache) {
                    // Cache allocation is optional: memory pressure never aborts a training step.
                    try {
                        auto e = std::make_shared<TargetEntry>();
                        e->fast = s->fast; e->residual = s->residual;
                        e->samples.assign(target, target+s->samples);
                        for (auto& r : s->resolutions) {
                            e->goals.push_back(r->goal);
                            if (s->residual) {
                                e->real.push_back(r->goalRe);
                                e->imag.push_back(r->goalIm);
                            }
                        }
                        s->cache->insert(hash, std::move(e));
                    } catch (const std::bad_alloc&) {}
                }
            }
            s->lastTarget.assign(target, target+s->samples);
        }
        for (size_t r = 0; r < s->resolutions.size(); r++)
            s->resolutions[r]->Forward(pred, target, s->samples, sums + 2 * r);
        return 0;
    } catch (...) { s->lastTarget.clear(); return -1; }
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
