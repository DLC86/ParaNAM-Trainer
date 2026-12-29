// SPDX-License-Identifier: GPL-3.0-only
// Output energy probe: weight * mean(y^2), over all samples of the entire
// batch, in squared normalized audio units. Synthetic mute captures contribute
// zero. It is an additive term and intentionally independent of target scale.
#pragma once
#include <algorithm>
#include "module.h"

namespace pnam::modules::paranam_module_probe
{
class Probe : public LossModule
{
public:
    explicit Probe(double weight) : weight(weight) {}
    size_t WordsPerWindow() const override { return 1; }
    void Prepare(const LossBatch& batch, std::span<float> table) const override
    {
        const double factor = batch.mute ? 0.0 :
            2.0 * weight / (double(batch.frames) * double(batch.targets.size()));
        std::fill(table.begin(), table.end(), float(factor));
    }
    void Record(gpugrad::GpuTrainingContext& context, const LossPlaces& at) const override
    {
        const struct {
            uint32_t output, outputStride, gradient, gradientStride, table, frames;
        } push = {at.output.GetOffset(), at.output.GetWindowStride(),
                  at.outputGradient.GetOffset(), at.outputGradient.GetWindowStride(),
                  at.table, uint32_t(at.frames)};
        context.Dispatch("paranam_module_probe", {}, push,
                         gpugrad::NumGroups(at.frames), uint32_t(at.windows));
    }
    void AddGradient(const LossWindow& at) const override
    {
        const float factor = at.table[0];
        for (size_t t = 0; t < at.frames; ++t)
            at.gradient[t] += factor * at.output[t];
    }
private:
    double weight;
};
inline const Module Declared = {
    "ParaNAM module probe", "Integration test: opt-in output energy term", true,
    {{"weight", 0, 1, 0, "", "Output energy weight"}},
    [](std::span<const double> v) -> std::unique_ptr<LossModule> {
        return std::make_unique<Probe>(v[0]);
    }
};
}
