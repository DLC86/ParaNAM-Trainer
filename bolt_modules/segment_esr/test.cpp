// SPDX-License-Identifier: GPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>
#include "segment_esr.h"

constexpr size_t Windows = 5, Frames = 257, Shift = 9;
constexpr double Minimum = -58, MuteWeight = 2.5, MedianPower = .024;

// Direct loss, independently evaluated in double precision for finite differences.
static double loss(const std::vector<float>& output, const std::vector<float>& target,
                   bool mute, size_t moved, double delta)
{
    size_t count = 0;
    double result = 0;
    for (size_t w = 0; w < Windows; ++w)
    {
        double energy = 0, error = 0;
        for (size_t t = 0; t < Frames; ++t)
        {
            const size_t i = w * Frames + t;
            const double y = target[i];
            const double diff = double(output[i]) + (i == moved ? delta : 0) - y;
            energy += y*y;
            error += diff*diff;
        }
        if (mute) result += error * MuteWeight / MedianPower / (Windows * Frames);
        else if (energy / Frames >= std::pow(10.0, Minimum / 10.0))
        {
            ++count;
            result += error / (energy + 1e-12);
        }
    }
    return mute ? result : result / std::max<size_t>(1, count);
}

int main()
{
    std::vector<float> output(Windows * Frames), target(output.size()), before(output.size()),
                       after(output.size()), cpu(output.size());
    const double levels[] = {.1, .02, .0001, .3, 0};
    for (size_t i = 0; i < output.size(); ++i)
    {
        output[i] = float(.07 * std::sin(i*.18));
        before[i] = float(.001 * std::cos(i*.13));
    }
    gpugrad::GpuDevice device;
    auto ctx = std::make_unique<gpugrad::GpuTrainingContext>(device, Windows, 4096, 4*output.size()+4096);
    gpugrad::GpuSpan<1> out, gradient;
    ctx->GetBufferArena().GetBuffer(out, Frames);
    ctx->GetBufferArena().GetBuffer(gradient, Frames);
    const pnam::modules::segment_esr::SegmentEsr module(Minimum);
    std::vector<float> table(Windows * module.WordsPerWindow());
    const uint32_t at = ctx->GetBufferArena().Allocate(table.size());
    const uint32_t offsetsAt = ctx->GetBufferArena().Allocate(Windows);
    std::vector<uint32_t> offsets(Windows);
    std::vector<float> data(Windows * (Frames + Shift + 3), 9.f);
    std::vector<const float*> targets;
    for (size_t w = 0; w < Windows; ++w)
    {
        offsets[w] = uint32_t(w * (Frames + Shift + 3));
        targets.push_back(target.data() + w*Frames);
    }
    for (int mode = 0; mode < 3; ++mode)
    {
        const bool mute = mode == 2;
        for (size_t w = 0; w < Windows; ++w)
            for (size_t t = 0; t < Frames; ++t)
            {
                const size_t i = w*Frames+t;
                target[i] = mode == 0 ? float(levels[w]*std::cos(i*.19)) : 0.f;
                data[offsets[w] + Shift + t] = target[i];
            }
        module.Prepare({targets, Frames, mute, 9.0, MuteWeight, MedianPower}, table);
        ctx->SetData(data.data(), data.size());
        ctx->Upload(out, output.data());
        ctx->Upload(gradient, before.data());
        ctx->Begin();
        ctx->RecordUpload(at, table.data(), table.size());
        ctx->RecordUpload(offsetsAt, offsets.data(), offsets.size());
        module.Record(*ctx, {at, out, gradient, Frames, Windows, offsetsAt, Shift});
        ctx->Submit();
        ctx->Download(gradient, after.data());
        cpu = before;
        for (size_t w = 0; w < Windows; ++w)
            module.AddGradient({std::span(table).subspan(w, 1),
                output.data()+w*Frames, target.data()+w*Frames, cpu.data()+w*Frames, Frames});
        for (size_t i = 0; i < output.size(); ++i)
        {
            const double h = 1e-5;
            const double expected = (loss(output,target,mute,i,h)-loss(output,target,mute,i,-h))/(2*h);
            const double gpu = double(after[i])-before[i], host = double(cpu[i])-before[i];
            const double tolerance = 2e-6*std::abs(expected) + 2e-8;
            if (!std::isfinite(gpu) || !std::isfinite(host) ||
                std::abs(gpu-expected)>tolerance || std::abs(host-expected)>tolerance ||
                std::abs(gpu-host)>tolerance)
            {
                std::fprintf(stderr,"Segment ESR mode %d sample %zu GPU=%g CPU=%g expected=%g\n",mode,i,gpu,host,expected);
                return 1;
            }
        }
        if (mode == 1 && (after != before || cpu != before))
            return 1;
    }
    std::puts("Segment ESR: CPU and Vulkan gradients match finite differences, including mute and no eligible windows");
    return 0;
}
