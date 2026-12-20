// A2 layer math as in nam-cpu-trainer NAM.h (cpugrad), one window per workgroup row (gl_WorkGroupID.y = window).
#extension GL_GOOGLE_include_directive : require
#ifdef H16
#extension GL_EXT_shader_16bit_storage : require
#endif
#ifdef PACKED
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
#ifdef COOP
layout(local_size_x = 32) in;
#elif defined(FORWARD_WG)
layout(local_size_x = 64, local_size_x_id = 5) in;
#else
layout(local_size_x = 64) in;
#endif
layout(std430, set = 0, binding = 0) buffer Arena { float m[]; };
layout(constant_id = 0) const int C = 8;
layout(constant_id = 1) const int K = 6;
layout(constant_id = 2) const int S = 16;  // samples per lane in the weight-gradient kernels
const uint T = 64 * S;  // samples per chunk (one partial sum per chunk)
float leaky(float v) { return v < 0.0 ? 0.01 * v : v; }

// Activations (x, act) through ldA/stA, gradients at layer inputs and pre-activations (dX, dPre) through ldG/stG.
// H16 (the *_h16 build of the kernels that touch them) stores both in 16 bits, inside their fp32 regions, to halve
// the memory traffic; arithmetic stays fp32. Activations are fp16. Gradients are tiny, below fp16's range without a
// scale factor, so they are bf16: the upper half of the float32, rounded to nearest, ties to even.
#ifdef H16
layout(std430, set = 0, binding = 0) buffer ArenaF16 { float16_t hf[]; };
layout(std430, set = 0, binding = 0) buffer ArenaBF16 { uint16_t hb[]; };
float ldA(uint base, uint off) { return float(hf[2 * base + off]); }
void stA(uint base, uint off, float v) { hf[2 * base + off] = float16_t(v); }
float ldG(uint base, uint off) { return uintBitsToFloat(uint(hb[2 * base + off]) << 16); }
void stG(uint base, uint off, float v) {
    uint u = floatBitsToUint(v);
    hb[2 * base + off] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#else
#define ldA(base, off) m[(base) + (off)]
#define ldG(base, off) m[(base) + (off)]
#define stA(base, off, v) m[(base) + (off)] = (v)
#define stG(base, off, v) m[(base) + (off)] = (v)
#endif

