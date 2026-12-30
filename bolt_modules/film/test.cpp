// SPDX-License-Identifier: GPL-3.0-only
#include <cstdio>
#include "film.h"
using namespace pnam::modules;
using pnam::modules::film::Film;
static ConditionerWidth Width(size_t c,bool neural){
    const std::vector<size_t> kernels={6,6,6,6,6,6,6,6,6,6,6,6,6,6,15,15,6,6,6,6,6,6,6};
    const std::vector<size_t> dilations={1,3,7,17,41,101,239,1,3,7,17,41,101,239,1,13,1,3,7,17,41,101,239};
    ConditionerWidth w;
    w.config={{"film",{{"conditioning",neural?"neural":"linear"}}},
        {"layers",nlohmann::json::array({{{"input_size",1},{"condition_size",1},{"channels",c},{"bottleneck",c},
        {"kernel_sizes",kernels},{"dilations",dilations},{"head",{{"out_channels",1},{"kernel_size",16},{"bias",true}}}}})}};
    w.networkWeights=c+16*c+1;
    for(auto k:kernels)w.networkWeights+=c*c*(k+1)+3*c;
    // Distinct values per tensor coordinate, generated separately for each width.
    auto tensor=[&](size_t o,size_t i,size_t k,float seed){
        for(size_t a=0;a<o;++a)for(size_t b=0;b<i;++b)for(size_t t=0;t<k;++t)
            w.weights.push_back(seed+.001f*a+.0001f*b+.00001f*t);
    };
    tensor(c,1,1,.02f);
    for(size_t l=0;l<kernels.size();++l){
        float s=.03f+.001f*l;
        tensor(c,c,kernels[l],s);tensor(c,1,1,s+.03f);tensor(c,1,1,s+.04f);
        tensor(c,c,1,s+.05f);tensor(c,1,1,s+.06f);
    }
    tensor(1,c,16,.07f);tensor(1,1,1,.08f);
    if(w.weights.size()!=w.networkWeights)throw std::runtime_error("test fixture layout");
    w.weights.push_back(.01f);
    if(neural){tensor(16,2,1,.01f);tensor(16,1,1,.02f);}
    for(size_t l=0;l<23;++l)tensor(2*c,neural?16:2,1,.001f*l);
    for(size_t l=0;l<23;++l)tensor(2*c,1,1,.002f*l);
    w.weights.resize(w.weights.size()+46*c,0.f);
    return w;
}
static bool Test(bool neural){
    auto l=Width(3,neural), f=Width(8,neural);
    Film module(ConditionerSource{{&l,&f},2});
    if(module.Export(0,.01f)!=l.weights||module.Export(1,.01f)!=f.weights)return false;
    std::vector<float> p={.25f,.75f};
    std::vector<float> w[2],g[2];module.Forward(p,w);
    Film onlyLite(ConditionerSource{{&l,nullptr},2});
    std::vector<float> wl[2];onlyLite.Forward(p,wl);
    if(wl[0]!=w[0]||!wl[1].empty())return false;
    for(size_t s=0;s<2;++s){
        g[s].resize(w[s].size());
        for(size_t i=0;i<g[s].size();++i)g[s][i]=std::sin(.057*i)*.01f;
    }
    // Finite differences of a dot product for both widths, including all
    // parameter groups and a sample of acoustic weights across every layer.
    auto grad=module.Backward(p,g);
    auto loss=[&](){module.Forward(p,w);double v=0;
        for(size_t s=0;s<2;++s)for(size_t i=0;i<w[s].size();++i)v+=double(w[s][i])*g[s][i];
        return v;};
    for(size_t j=0;j<module.params.size();++j){
        auto& a=module.params[j].values;
        for(size_t i=0;i<a.size();i+=std::max<size_t>(1,a.size()/113)){
            float old=a[i],eps=.001f;a[i]=old+eps;double plus=loss();a[i]=old-eps;double minus=loss();a[i]=old;
            if(std::abs((plus-minus)/(2*eps)-grad[j][i])>.00025*(1+std::abs(grad[j][i])))return false;
        }
    }
    g[1].clear();
    auto liteGrad=module.Backward(p,g),ref=onlyLite.Backward(p,g);
    if(liteGrad.size()!=ref.size())return false;
    // Independent Lite gradient must be represented by the same joint model;
    // check the shared hidden layer, which has identical array layout.
    if(neural)for(size_t j=1;j<=2;++j)for(size_t i=0;i<ref[j].size();++i)
        if(std::abs(liteGrad[j][i]-ref[j][i])>1e-6f)return false;
    return true;
}
int main(){
    if(!Test(false)||!Test(true))return 1;
    std::puts("FiLMA2 linear/neural shared weights, single width and finite differences passed");
    return 0;
}
