// SPDX-License-Identifier: GPL-3.0-only
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>
#include "paranam_module_probe.h"

constexpr size_t Windows = 4, Frames = 257;
constexpr double Weight = .2;

static double loss(const std::vector<float>& signal, size_t move, double delta, bool mute)
{
    if (mute) return 0;
    double sum = 0;
    for (size_t i = 0; i < signal.size(); ++i) {
        const double x = signal[i] + (i == move ? delta : 0);
        sum += x * x;
    }
    return Weight * sum / signal.size();
}

int main()
{
    std::vector<float> output(Windows * Frames), before(output.size()), after(output.size()), cpu(output.size());
    std::vector<const float*> targets;
    for (size_t i = 0; i < output.size(); ++i) {
        output[i] = float(std::sin(i * .17) * .3);
        before[i] = float(std::cos(i * .13) * .001);
    }
    for (size_t w = 0; w < Windows; ++w) targets.push_back(output.data() + w * Frames);
    gpugrad::GpuDevice device;
    auto context = std::make_unique<gpugrad::GpuTrainingContext>(device, Windows, 4096, 4 * output.size() + 4096);
    gpugrad::GpuSpan<1> out, gradient;
    context->GetBufferArena().GetBuffer(out, Frames);
    context->GetBufferArena().GetBuffer(gradient, Frames);
    const pnam::modules::paranam_module_probe::Probe module(Weight);
    std::vector<float> table(Windows * module.WordsPerWindow());
    const uint32_t at = context->GetBufferArena().Allocate(table.size());
    for (bool mute : {false, true}) {
        module.Prepare({targets, Frames, mute}, table);
        context->Upload(out, output.data());
        context->Upload(gradient, before.data());
        context->Begin();
        context->RecordUpload(at, table.data(), table.size());
        module.Record(*context, {at, out, gradient, Frames, Windows, 0, 0});
        context->Submit();
        context->Download(gradient, after.data());
        cpu = before;
        for (size_t w = 0; w < Windows; ++w) {
            module.AddGradient({std::span(table).subspan(w * module.WordsPerWindow(), module.WordsPerWindow()),
                                output.data() + w * Frames, targets[w], cpu.data() + w * Frames, Frames});
        }
        for (size_t i = 0; i < output.size(); ++i) {
            const double h = 1e-4;
            const double wanted = (loss(output, i, h, mute) - loss(output, i, -h, mute)) / (2 * h);
            const double got = double(after[i]) - before[i];
            const double gotCpu = double(cpu[i]) - before[i];
            if (!std::isfinite(got) || !std::isfinite(gotCpu) ||
                std::abs(got - wanted) > 2e-8 || std::abs(gotCpu - wanted) > 2e-8 ||
                std::abs(got - gotCpu) > 2e-8) {
                std::fprintf(stderr, "gradient mismatch sample %zu mute=%d: GPU=%g CPU=%g expected=%g\n", i, mute, got, gotCpu, wanted);
                return 1;
            }
        }
    }
    std::puts("ParaNAM module probe: CPU and GPU gradient and mute tests passed");
    return 0;
}
