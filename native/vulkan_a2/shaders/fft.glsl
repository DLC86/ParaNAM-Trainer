// Radix-2 complex FFT of NF points in shared memory (256 threads), twiddles tw[k] = exp(-2 pi i k / NF).
#extension GL_GOOGLE_include_directive : require
layout(local_size_x = 256, local_size_x_id = 2) in;
layout(std430, set = 0, binding = 0) buffer Arena { float m[]; };
layout(constant_id = 0) const int NF = 1024;
layout(constant_id = 1) const int LOG = 10;
shared vec2 buf[NF];
shared vec2 tw[NF / 2];
shared float red[512];

void load_twiddles(uint twB) {
    for (uint k = gl_LocalInvocationID.x; k < NF / 2; k += gl_WorkGroupSize.x) tw[k] = vec2(m[twB + 2 * k], m[twB + 2 * k + 1]);
}

// Producers place the inputs in bit-reversed order directly. This removes
// the second shared-memory pass and its workgroup barrier from every FFT.
uint fft_input_index(uint i) { return bitfieldReverse(i) >> (32 - LOG); }
void fft() {
    uint lid = gl_LocalInvocationID.x;
    barrier();
    for (uint len = 2; len <= uint(NF); len <<= 1) {
        uint half_ = len >> 1, step = uint(NF) / len;
        for (uint k = lid; k < uint(NF) / 2; k += gl_WorkGroupSize.x) {
            uint pos = k % half_, i = (k / half_) * len + pos, j = i + half_;
            vec2 w = tw[pos * step], b = buf[j];
            vec2 t = vec2(w.x * b.x - w.y * b.y, w.x * b.y + w.y * b.x);
            vec2 a = buf[i];
            buf[i] = a + t;
            buf[j] = a - t;
        }
        barrier();
    }
}

// Fixed-order sum of two values over the 256 threads; every thread gets the result.
vec2 reduce2(vec2 v) {
    uint lid = gl_LocalInvocationID.x;
    barrier();
    red[2 * lid] = v.x; red[2 * lid + 1] = v.y;
    barrier();
    for (uint s = gl_WorkGroupSize.x/2; s > 0; s >>= 1) {
        if (lid < s) { red[2 * lid] += red[2 * (lid + s)]; red[2 * lid + 1] += red[2 * (lid + s) + 1]; }
        barrier();
    }
    return vec2(red[0], red[1]);
}

