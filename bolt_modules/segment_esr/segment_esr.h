// SPDX-License-Identifier: GPL-3.0-only
// Segment ESR, ported from ParaNAM Trainer's paranam/fast_cpu_loss.py
// (waveform_gradient and waveform_coefficients) and nam/models/losses.py
// at d5c33c6d0015143fbe338cb014781ad51fcd62f4.
// L = mean over eligible windows of sum((output-target)^2)/(sum(target^2)+1e-12).
// A window counts exactly when its target RMS >= minimum dBFS. The loss is
// dimensionless; no eligible windows gives zero. Synthetic mute instead uses
// muteWeight / medianPower * mean squared error over the whole batch.
// As in ParaNAM, the capture-level MSE scale is not used by Segment ESR.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "module.h"

namespace pnam::modules::segment_esr
{
class SegmentEsr : public LossModule
{
public:
    explicit SegmentEsr(double minimum) : minimum(minimum) {}
    size_t WordsPerWindow() const override { return 1; }

    void Prepare(const LossBatch& batch, std::span<float> table) const override
    {
        std::fill(table.begin(), table.end(), 0.0f);
        if (!batch.frames || batch.targets.empty()) return;
        if (batch.mute)
        {
            if (!(batch.medianPower > 0) || !std::isfinite(batch.medianPower))
                throw std::runtime_error("Segment ESR synthetic mute needs positive reference energy");
            const double factor = 2 * batch.muteWeight / (batch.medianPower * double(batch.frames) * double(batch.targets.size()));
            std::fill(table.begin(), table.end(), float(factor));
            return;
        }
        const double threshold = double(batch.frames) * std::pow(10.0, minimum / 10.0);
        std::vector<double> energies(batch.targets.size());
        size_t eligible = 0;
        for (size_t w = 0; w < batch.targets.size(); ++w)
        {
            double energy = 0;
            for (size_t t = 0; t < batch.frames; ++t)
            {
                const double y = batch.targets[w][t];
                energy += y * y;
            }
            if (energy >= threshold)
            {
                energies[w] = energy;
                ++eligible;
            }
        }
        if (!eligible) return;
        for (size_t w = 0; w < energies.size(); ++w)
            if (energies[w] > 0)
                table[w] = float(2.0 / ((energies[w] + 1e-12) * double(eligible)));
    }

    void Record(gpugrad::GpuTrainingContext& context, const LossPlaces& at) const override
    {
        const struct {
            uint32_t output, outputStride, gradient, gradientStride, table, frames, targetOffsets, targetShift;
        } push = {at.output.GetOffset(), at.output.GetWindowStride(),
                  at.outputGradient.GetOffset(), at.outputGradient.GetWindowStride(),
                  at.table, uint32_t(at.frames), at.targetOffsets, at.targetShift};
        context.Dispatch("segment_esr", {}, push, gpugrad::NumGroups(at.frames), uint32_t(at.windows));
    }

    void AddGradient(const LossWindow& at) const override
    {
        const float factor = at.table[0];
        if (!factor) return;
        for (size_t t = 0; t < at.frames; ++t)
            at.gradient[t] += (at.output[t] - at.target[t]) * factor;
    }
private:
    double minimum;
};

inline const Module Declared = {
    "ESR per segment", "Mean ESR of eligible target windows instead of waveform MSE", false,
    {{"minimum", -120, -1, -58, "dBFS", "Minimum target RMS of an eligible window"}},
    [](std::span<const double> v) -> std::unique_ptr<LossModule> {
        return std::make_unique<SegmentEsr>(v[0]);
    },
    true
};
}
