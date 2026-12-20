// SPDX-License-Identifier: GPL-3.0-only
// AMX-BF16 weight-gradient outer products, using two BF16 terms per FP32
// operand and all four cross-products. No AMX instructions until per-thread
// OS permission succeeds. Keeps the original FP32 SIMD fallback.
#include "amx_outer.h"
#include <immintrin.h>
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>

namespace paranam_amx {
static bool permitted() noexcept {
    const char* mode = std::getenv("PARANAM_FAST_CPU_AMX");
    if (!mode || std::strcmp(mode, "1") != 0) return false;
    static thread_local const bool enabled = [] {
        unsigned a,b,c,d;
        if (!__get_cpuid_count(7,0,&a,&b,&c,&d) || !(d&(1u<<22)) || !(d&(1u<<24))) return false;
        // Linux ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA (18).
        return syscall(SYS_arch_prctl, 0x1023, 18ul) == 0;
    }();
    return enabled;
}

static uint16_t bf16(float x) noexcept {
    uint32_t u;
    std::memcpy(&u,&x,4);
    u += 0x7fffu + ((u>>16)&1u);
    return uint16_t(u>>16);
}
static float fp32(uint16_t x) noexcept {
    uint32_t u=uint32_t(x)<<16; float f;
    std::memcpy(&f,&u,4); return f;
}
static void split(float x, uint16_t& hi, uint16_t& lo) noexcept {
    hi=bf16(x); lo=bf16(x-fp32(hi));
}
struct alignas(64) TileConfig {
    uint8_t palette=1, start=0, reserved[14]{};
    uint16_t colsb[8]{}, reserved2[8]{};
    uint8_t rows[8]{}, reserved3[8]{};
};
static_assert(sizeof(TileConfig)==64);

// Compiled only on Linux x86-64 with AMX compiler support. Target attributes
// isolate instruction generation from the feature/permission check.
__attribute__((target("amx-tile,amx-bf16")))
static void tiled(const float* r,const float* c,float* o,size_t n,int nr,int nc) noexcept {
    TileConfig cfg;
    cfg.colsb[0]=uint16_t(nr*4); cfg.rows[0]=uint8_t(nc);
    cfg.colsb[1]=cfg.colsb[2]=64; cfg.rows[1]=cfg.rows[2]=uint8_t(nc);
    cfg.colsb[3]=cfg.colsb[4]=uint16_t(nr*4); cfg.rows[3]=cfg.rows[4]=16;
    alignas(64) uint16_t ah[16][32]{}, al[16][32]{}, bh[16][32]{}, bl[16][32]{};
    alignas(64) float out[16][16]{};
    _tile_loadconfig(&cfg);
    _tile_zero(0);
    for(size_t t=0;t<n;t+=32) {
        const size_t count=n-t<32?n-t:32;
        for(int i=0;i<nc;++i) for(size_t k=0;k<32;++k) {
            split(k<count?c[(t+k)*nc+i]:0.f,ah[i][k],al[i][k]);
        }
        for(size_t k=0;k<32;++k) for(int j=0;j<nr;++j)
            split(k<count?r[(t+k)*nr+j]:0.f,bh[k/2][2*j+k%2],bl[k/2][2*j+k%2]);
        _tile_loadd(1,ah,64); _tile_loadd(2,al,64);
        _tile_loadd(3,bh,64); _tile_loadd(4,bl,64);
        _tile_dpbf16ps(0,1,3);
        _tile_dpbf16ps(0,1,4);
        _tile_dpbf16ps(0,2,3);
        _tile_dpbf16ps(0,2,4);
    }
    _tile_stored(0,out,64);
    _tile_release();
    for(int i=0;i<nc;++i) for(int j=0;j<nr;++j) o[i*nr+j]+=out[i][j];
}
bool accumulate(const float* r,const float* c,float* o,size_t n,int nr,int nc) noexcept {
    if (nr<8 || nc<8 || nr>16 || nc>16 || n<256 || !permitted()) return false;
    // BF16 subnormal/overflow behaviour is not equivalent to FP32. Reject
    // extreme or nonfinite operands before modifying the output.
    auto safe=[](const float* x,size_t count) {
        for(size_t i=0;i<count;++i) {
            float a=std::abs(x[i]);
            if(!std::isfinite(a) || a>1e12f || (a!=0 && a<1e-12f)) return false;
        }
        return true;
    };
    if (!safe(r,n*nr) || !safe(c,n*nc)) return false;
    tiled(r,c,o,n,nr,nc); return true;
}
}
extern "C" __attribute__((visibility("default")))
int paranam_amx_outer(const float* r,const float* c,float* o,size_t n,int nr,int nc) noexcept {
    return paranam_amx::accumulate(r,c,o,n,nr,nc)?1:0;
}
