// SPDX-License-Identifier: GPL-3.0-only
// ParaNAM's trainable IR, as in paranam/trainable_ir.py at 60dfe377.
// y[t] = x[t+C] + sum(h[k-1]*x[t+C-k], k=1..C), C=taps-1.
// Tap zero remains exactly one; only the tail is trained independently for
// each width. Gradients sum over windows, with no additional normalization.
// The .nam is the existing Sequential(WaveNet, bias-free Linear) format.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "module.h"

namespace pnam::modules::trainable_ir {
class TrainableIR final : public FilterModule {
public:
    explicit TrainableIR(const nlohmann::json& model) {
        const auto& ir = RequireIR(model);
        const auto taps = ir.at("config").at("receptive_field").get<size_t>();
        if (taps < 2 || taps > 8192) throw std::runtime_error("trainable_ir: taps must be 2..8192");
        context_ = taps-1;
        nlohmann::json network;
        Split(model,network);
    }
    size_t Weights() const override { return context_; }
    size_t Context() const override { return context_; }
    std::vector<float> Split(const nlohmann::json& model,nlohmann::json& network) const override {
        const auto& ir=RequireIR(model);
        network=model.at("config").at("models").at(0);
        const auto& cfg=ir.at("config");
        auto w=ir.at("weights").get<std::vector<float>>();
        if(cfg.at("receptive_field")!=context_+1 || w.size()!=context_+1 || cfg.value("bias",false)
           || w[0]!=1.f || !std::all_of(w.begin(),w.end(),[](float v){return std::isfinite(v);}))
            throw std::runtime_error("trainable_ir: invalid FIR or mismatched Lite/Full tap count");
        return {w.begin()+1,w.end()};
    }
    nlohmann::json Join(const nlohmann::json& network,std::span<const float> h) const override {
        if(network.at("architecture")!="WaveNet" || h.size()!=context_)
            throw std::runtime_error("trainable_ir: invalid network or weights");
        std::vector<float> w={1.f}; w.insert(w.end(),h.begin(),h.end());
        nlohmann::json ir={{"version",network.at("version")},{"architecture","Linear"},
            {"config",{{"receptive_field",context_+1},{"bias",false}}},{"weights",w},
            {"sample_rate",network.at("sample_rate")},{"metadata",nlohmann::json::object()}};
        return {{"version",network.at("version")},{"architecture","Sequential"},
            {"config",{{"models",nlohmann::json::array({network,ir})}}},{"weights",nlohmann::json::array()},
            {"sample_rate",network.at("sample_rate")},{"metadata",network.value("metadata",nlohmann::json::object())}};
    }
    void Forward(std::span<const float> h,const float* x,float* y,size_t frames) const override {
        for(size_t t=0;t<frames;++t) {
            double sum=x[t+context_];
            for(size_t k=1;k<=context_;++k) sum+=double(h[k-1])*x[t+context_-k];
            y[t]=float(sum);
        }
    }
    void Backward(std::span<const float> h,const float* x,const float* dy,float* dx,
                  std::span<float> dh,size_t frames) const override {
        for(size_t j=0;j<frames+context_;++j) {
            double sum=j>=context_ && j-context_<frames ? dy[j-context_] : 0.;
            const size_t k0=std::max<size_t>(1,context_>j?context_-j:0);
            const size_t k1=std::min(context_,frames+context_-1-j);
            for(size_t k=k0;k<=k1;++k) sum+=double(h[k-1])*dy[j+k-context_];
            dx[j]=float(sum);
        }
        for(size_t k=1;k<=context_;++k) {
            double sum=0; for(size_t t=0;t<frames;++t) sum+=double(dy[t])*x[t+context_-k];
            dh[k-1]=float(sum);
        }
    }
    void RecordForward(gpugrad::GpuTrainingContext& ctx,const FilterPlaces& at) const override {
        ctx.Dispatch("trainable_ir",{0u},Push(at,at.input,at.output),gpugrad::NumGroups(at.frames),uint32_t(at.windows));
    }
    void RecordBackward(gpugrad::GpuTrainingContext& ctx,const FilterPlaces& at) const override {
        ctx.Dispatch("trainable_ir",{1u},Push(at,at.inputGradient,at.outputGradient),gpugrad::NumGroups(at.frames+context_),uint32_t(at.windows));
        ctx.Dispatch("trainable_ir",{2u},Push(at,at.input,at.outputGradient),uint32_t(context_),1);
    }
private:
    size_t context_=0;
    static const nlohmann::json& RequireIR(const nlohmann::json& model) {
        if(model.value("architecture","")!="Sequential") throw std::runtime_error("trainable_ir requires Sequential");
        const auto& models=model.at("config").at("models");
        if(models.size()!=2 || models.at(0).at("architecture")!="WaveNet" || models.at(1).at("architecture")!="Linear")
            throw std::runtime_error("trainable_ir requires WaveNet followed by Linear");
        return models.at(1);
    }
    struct Places {uint32_t x,xStride,y,yStride,weight,gradient,frames,context,windows;};
    Places Push(const FilterPlaces& at,const gpugrad::GpuSpan<1>& x,const gpugrad::GpuSpan<1>& y) const {
        return {x.GetOffset(),x.GetWindowStride(),y.GetOffset(),y.GetWindowStride(),at.weights,at.weightsGradient,
            uint32_t(at.frames),uint32_t(context_),uint32_t(at.windows)};
    }
};
inline const Module Declared={"Trainable IR","Causal FIR with fixed tap zero; taps from the static template",true,{},
    nullptr,false,nullptr,"Sequential",
    [](std::span<const double>,const nlohmann::json& model)->std::unique_ptr<FilterModule>{return std::make_unique<TrainableIR>(model);}};
}
