// One 32-lane subgroup per workgroup. Inputs to the cooperative multiply
// are FP16, accumulators FP32. Scale BF16 derivatives to preserve small values.
shared float16_t cmA[256], cmB[256];
shared float cmOutput[256];
float derivativeScale(float peak) {
    return peak > 0.0 && !isinf(peak) && !isnan(peak)
        ? exp2(clamp(-4.0 - floor(log2(peak)), -100.0, 100.0)) : 1.0;
}
#define ACCUM coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
void multiplyTile(inout ACCUM accum) {
    barrier();
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a;
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;
    coopMatLoad(a, cmA, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(b, cmB, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
    accum = coopMatMulAdd(a, b, accum);
    barrier();
}
