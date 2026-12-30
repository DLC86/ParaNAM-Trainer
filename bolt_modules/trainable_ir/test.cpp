// SPDX-License-Identifier: GPL-3.0-only
#include <cstdio>
#include <cmath>
#include "trainable_ir.h"
int main(){
    using namespace pnam::modules::trainable_ir;
    constexpr size_t N=53,C=7;
    nlohmann::json wave={{"version","0.7.0"},{"architecture","WaveNet"},{"config",nlohmann::json::object()},
        {"weights",{0.5f}},{"sample_rate",48000},{"metadata",nlohmann::json::object()}};
    nlohmann::json ir={{"architecture","Linear"},{"config",{{"receptive_field",C+1},{"bias",false}}},
        {"weights",{1.,.04,-.03,.02,.1,-.04,.05,-.02}}};
    nlohmann::json model={{"architecture","Sequential"},{"config",{{"models",nlohmann::json::array({wave,ir})}}}};
    TrainableIR filter(model); nlohmann::json net;
    auto h=filter.Split(model,net); if(net!=wave||filter.Context()!=C)return 1;
    auto joined=filter.Join(net,h); nlohmann::json back;
    if(filter.Split(joined,back)!=h||back!=net)return 1;
    std::vector<float> x(N+C),dy(N),dx(N+C),dh(C),y(N);
    for(size_t i=0;i<x.size();++i)x[i]=float(std::sin(i*.18));
    for(size_t i=0;i<N;++i)dy[i]=float(std::cos(i*.31));
    filter.Forward(h,x.data(),y.data(),N);
    filter.Backward(h,x.data(),dy.data(),dx.data(),dh,N);
    auto loss=[&](size_t moved,double by,bool weight){
        double sum=0;
        for(size_t t=0;t<N;++t){
            auto sample=[&](size_t j){return double(x[j])+(!weight&&j==moved?by:0.);};
            double value=sample(t+C);
            for(size_t k=1;k<=C;++k)value+=(double(h[k-1])+(weight&&k-1==moved?by:0.))*sample(t+C-k);
            sum+=value*dy[t];
        }return sum;
    };
    for(bool weight:{false,true})for(size_t i=0;i<(weight?C:N+C);++i){
        double expected=(loss(i,1e-4,weight)-loss(i,-1e-4,weight))/2e-4;
        if(std::abs(expected-(weight?dh[i]:dx[i]))>1e-5*(1+std::abs(expected)))return 1;
    }
    std::puts("Trainable IR CPU finite differences and NAM round trip passed");
    return 0;
}
