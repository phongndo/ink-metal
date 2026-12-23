#include <metal_stdlib>
using namespace metal;

// All logits of 16 rows, straight from the definition: one SIMD group per token.
kernel void head_reference(device const bfloat4* W [[buffer(0)]], device const half4* X [[buffer(1)]],
                           device float* logit [[buffer(2)]], constant uint& tokens [[buffer(3)]],
                           uint token [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint ROWS = 16, QUADS = 576;
    float sum[ROWS] = {};
    for (uint i = lane; i < QUADS; i += 32) {
        const float4 w = float4(W[ulong(token) * QUADS + i]);
        for (uint r = 0; r < ROWS; r++) sum[r] += dot(w, float4(X[r * QUADS + i]));
    }
    for (uint r = 0; r < ROWS; r++) {
        const float s = simd_sum(sum[r]);
        if (lane == 0) logit[r * tokens + token] = s;
    }
}
