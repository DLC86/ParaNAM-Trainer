// SPDX-License-Identifier: GPL-3.0-only
// ParaNAM FiLMA2: one shared acoustic network and one shared affine conditioner.
// Serialization follows nam/models/parametric/_film_a2.py (60dfe377).
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#include "module.h"

namespace pnam::modules::film {
class Film final : public ConditionerModule {
    static constexpr size_t layers=23;
    static constexpr size_t none=std::numeric_limits<size_t>::max();
    struct Entry {size_t base, gamma, beta;};
    std::vector<Entry> map[2];
    size_t channels[2]={}, wide=0, input=0, hidden=0, feat=0, positions=0;
    size_t rw=0, rb=0;
    static void Require(bool good,const char* why){if(!good)throw std::runtime_error(why);}
    static std::vector<size_t> Kernels(){
        std::vector<size_t> k(23,6); k[14]=k[15]=15; return k;
    }
    static std::vector<size_t> Dilations(){
        return {1,3,7,17,41,101,239,1,3,7,17,41,101,239,1,13,1,3,7,17,41,101,239};
    }
    // Tensors in registration/NAM order: rechannel; per layer conv, bias,
    // condition mixer, residual 1x1, residual bias; final head and bias.
    static std::vector<Entry> Layout(size_t C,size_t W){
        std::vector<Entry> out; size_t off=0;
        auto tensor=[&](size_t o,size_t i,size_t k,size_t O,size_t I,size_t layer,bool gamma,bool beta){
            for(size_t a=0;a<o;++a)for(size_t b=0;b<i;++b)for(size_t t=0;t<k;++t){
                size_t s=(layer*W+a)*2;
                out.push_back({off+(a*I+b)*k+t,gamma?s:none,beta?s+1:none});
            }
            off+=O*I*k;
        };
        tensor(C,1,1,W,1,0,false,false);
        auto ks=Kernels();
        for(size_t l=0;l<layers;++l){
            tensor(C,C,ks[l],W,W,l,true,false);
            tensor(C,1,1,W,1,l,true,true);
            tensor(C,1,1,W,1,l,true,false);
            tensor(C,C,1,W,W,l,false,false);
            tensor(C,1,1,W,1,l,false,false);
        }
        tensor(1,C,16,1,W,0,false,false); tensor(1,1,1,1,1,0,false,false);
        return out;
    }
    static size_t Check(const ConditionerWidth& w,size_t side){
        const auto& ls=w.config.at("layers"); Require(ls.size()==1,"FiLMA2 requires one A2 layer array");
        const auto& a=ls.at(0); size_t C=a.at("channels");
        Require(C==(side==0?3u:8u),"FiLMA2 invalid width");
        Require(a.at("input_size")==1 && a.at("condition_size")==1 && a.value("bottleneck",C)==C
            && a.at("kernel_sizes")==Kernels() && a.at("dilations")==Dilations(),
            "FiLMA2 unsupported acoustic topology");
        const auto& head=a.at("head");
        Require(head.at("out_channels")==1 && head.at("kernel_size")==16 && head.at("bias")==true,
            "FiLMA2 unsupported head");
        Require(a.value("layer1x1",nlohmann::json::object()).value("active",true)
            && !a.value("head1x1",nlohmann::json::object()).value("active",false),"FiLMA2 unsupported residual/head topology");
        Require(Layout(C,C).size()==w.networkWeights,"FiLMA2 unexpected network weight count");
        return C;
    }
    std::vector<float> Features(std::span<const float> controls) const{
        Require(controls.size()==input,"FiLMA2 encoded control count mismatch");
        if(!hidden)return {controls.begin(),controls.end()};
        std::vector<float> f(hidden);
        for(size_t j=0;j<hidden;++j){
            float s=params[2].values[j];
            for(size_t i=0;i<input;++i)s+=params[1].values[j*input+i]*controls[i];
            f[j]=std::max(0.f,s);
        }
        return f;
    }
    std::vector<float> Coeff(std::span<const float> f) const{
        std::vector<float> c=params[rb].values;
        for(size_t j=0;j<positions;++j)for(size_t i=0;i<feat;++i)c[j]+=params[rw].values[j*feat+i]*f[i];
        return c;
    }
public:
    explicit Film(const ConditionerSource& source){
        input=source.inputs; Require(input>0,"FiLMA2 needs controls");
        wide=source.widths[1]?1:0; Require(source.widths[wide]!=nullptr,"FiLMA2 missing width");
        const auto& w=*source.widths[wide]; const auto mode=w.config.at("film").at("conditioning").get<std::string>();
        Require(mode=="linear"||mode=="neural","FiLMA2 unknown conditioner");
        hidden=mode=="neural"?16:0; feat=hidden?hidden:input;
        for(size_t s=0;s<2;++s)if(source.widths[s]){
            channels[s]=Check(*source.widths[s],s);
            Require(source.widths[s]->config.at("film").at("conditioning")==mode,"FiLMA2 mixed conditioner types");
        }
        const size_t W=channels[wide]; positions=2*layers*W;
        for(size_t s=0;s<2;++s)if(channels[s])map[s]=Layout(channels[s],W);
        Require(std::all_of(w.weights.begin(),w.weights.end(),[](float x){return std::isfinite(x);}),"FiLMA2 non-finite weights");
        size_t at=0;
        auto take=[&](size_t n,bool network){
            Require(at+n<=w.weights.size(),"FiLMA2 too few weights");
            params.push_back({{w.weights.begin()+at,w.weights.begin()+at+n},network}); at+=n;
        };
        take(w.networkWeights,true); ++at; // fixed head scale
        if(hidden){take(hidden*input,false);take(hidden,false);}
        rw=params.size();take(positions*feat,false);rb=params.size();take(positions,false);
        Require(w.weights.size()==at+positions && std::all_of(w.weights.begin()+at,w.weights.end(),[](float x){return x==0;}),"FiLMA2 invalid reserved anchor");
        // Lite must be exactly the shared prefix, not independent parameters.
        for(size_t s=0;s<2;++s)if(channels[s]){
            const auto& q=*source.widths[s];
            Require(q.weights.size()>q.networkWeights,"FiLMA2 missing head scale");
            Require(Export(s,q.weights[q.networkWeights])==q.weights,"FiLMA2 inconsistent shared weights");
        }
    }
    void Forward(std::span<const float> controls,std::vector<float> (&weights)[2]) const override{
        auto f=Features(controls),c=Coeff(f);
        for(size_t s=0;s<2;++s){
            weights[s].resize(map[s].size());
            for(size_t j=0;j<map[s].size();++j){
                auto e=map[s][j]; float v=params[0].values[e.base];
                if(e.gamma!=none)v*=1.f+c[e.gamma];
                if(e.beta!=none)v+=c[e.beta];
                weights[s][j]=v;
            }
        }
    }
    std::vector<std::vector<float>> Backward(std::span<const float> controls,const std::vector<float> (&gradient)[2]) const override{
        auto f=Features(controls),c=Coeff(f);
        std::vector<std::vector<float>> g;
        for(const auto& p:params)g.emplace_back(p.values.size(),0.f);
        std::vector<float> d(positions,0.f);
        for(size_t s=0;s<2;++s)if(!gradient[s].empty()){
            Require(gradient[s].size()==map[s].size(),"FiLMA2 gradient size mismatch");
            for(size_t j=0;j<map[s].size();++j){
                auto e=map[s][j];float v=gradient[s][j];
                g[0][e.base]+=e.gamma==none?v:v*(1.f+c[e.gamma]);
                if(e.gamma!=none)d[e.gamma]+=v*params[0].values[e.base];
                if(e.beta!=none)d[e.beta]+=v;
            }
        }
        std::vector<float> df(feat,0.f);
        for(size_t j=0;j<positions;++j){
            g[rb][j]=d[j];
            for(size_t i=0;i<feat;++i){
                g[rw][j*feat+i]=d[j]*f[i];df[i]+=d[j]*params[rw].values[j*feat+i];
            }
        }
        if(hidden)for(size_t j=0;j<hidden;++j){
            float v=f[j]>0.f?df[j]:0.f;g[2][j]=v;
            for(size_t i=0;i<input;++i)g[1][j*input+i]=v*controls[i];
        }
        return g;
    }
    std::vector<float> Export(size_t s,float headScale) const override{
        Require(s<2&&channels[s],"FiLMA2 width not present");
        std::vector<float> v;
        for(auto e:map[s])v.push_back(params[0].values[e.base]);
        v.push_back(headScale);
        if(hidden)for(size_t i=1;i<=2;++i)v.insert(v.end(),params[i].values.begin(),params[i].values.end());
        const size_t W=channels[wide],C=channels[s];
        for(size_t l=0;l<layers;++l)for(size_t j=0;j<2*C;++j){
            size_t k=l*2*W+j;v.insert(v.end(),params[rw].values.begin()+k*feat,params[rw].values.begin()+(k+1)*feat);
        }
        for(size_t l=0;l<layers;++l)for(size_t j=0;j<2*C;++j)v.push_back(params[rb].values[l*2*W+j]);
        v.resize(v.size()+2*layers*C,0.f);return v;
    }
};
inline const Module Declared={"FiLMA2","Shared A2 acoustic weights with a linear or neural FiLM conditioner",false,{},nullptr,false,
    [](std::span<const double>,const ConditionerSource& source)->std::unique_ptr<ConditionerModule>{return std::make_unique<Film>(source);},"FiLMA2"};
}
