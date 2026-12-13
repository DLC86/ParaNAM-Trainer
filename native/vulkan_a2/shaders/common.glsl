// A2 layer math as in nam-cpu-trainer NAM.h (cpugrad), one window per workgroup row (gl_WorkGroupID.y = window).
#extension GL_GOOGLE_include_directive : require
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 0) buffer Arena { float m[]; };
layout(constant_id = 0) const int C = 8;
layout(constant_id = 1) const int K = 6;
layout(constant_id = 2) const int S = 16;  // samples per lane in the weight-gradient kernels
const uint T = 64 * S;  // samples per chunk (one partial sum per chunk)
float leaky(float v) { return v < 0.0 ? 0.01 * v : v; }
