// SPDX-License-Identifier: GPL-3.0-only
// Native A2 training kernels from Mike Oliphant's nam-cpu-trainer.
#include <algorithm>
#include <cmath>
#include <tuple>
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
