// Direct transcription of the reference experts, one pair at a time. Slow; the oracle for src/shaders/moe.metal.
#include <metal_stdlib>
using namespace metal;

struct RefP {
    uint rows;
    uint fp8; // MXFP8 weights instead of NVFP4
};

inline float e4m3(uchar b) {
    const uint e = b >> 3 & 15, m = b & 7;
    const float v = e ? ldexp(1.0f + m / 8.0f, int(e) - 7) : ldexp(m / 8.0f, -6);
    return b & 128 ? -v : v;
}
inline float e2m1(uint c) {
    const float t[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return c & 8 ? -t[c & 7] : t[c & 7];
}
inline float weight(device const uchar* W, device const uchar* S, float amax, uint fp8, ulong row, uint in, uint c) {
    if (fp8) return e4m3(W[row * in + c]) * ldexp(1.0f, int(S[row * (in / 32) + c / 32]) - 127);
    const uint b = W[(row * in + c) / 2];
    return e2m1(c & 1 ? b >> 4 : b & 15) * e4m3(S[row * (in / 16) + c / 16]) * amax;
}

kernel void ref_route(device const bfloat* gate [[buffer(0)]], device const float* bias [[buffer(1)]],
                      device const half* X [[buffer(2)]], device uint* expert [[buffer(3)]],
                      device float* share [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], threadgroup float* score [[threadgroup(0)]]) {
    float s = 0;
    for (uint i = 0; i < 2304; i++) s += float(gate[tid * 2304 + i]) * float(X[row * 2304 + i]);
    score[tid] = 1.0f / (1.0f + exp(-s));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    bool used[128] = {};
    float sum = 0;
    for (uint k = 0; k < 8; k++) {
        uint best = 0;
        float top = -INFINITY;
        for (uint e = 0; e < 128; e++)
            if (!used[e] && score[e] + bias[e] > top) {
                top = score[e] + bias[e];
                best = e;
            }
        used[best] = true;
        expert[row * 8 + k] = best;
        share[row * 8 + k] = score[best];
        sum += score[best];
    }
    for (uint k = 0; k < 8; k++) share[row * 8 + k] *= 8.0f / (sum + 1e-20f);
}

kernel void ref_in(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
                   device const float* amax [[buffer(2)]], device const float* denominator [[buffer(3)]],
                   device const uint* expert [[buffer(4)]], device const half* X [[buffer(5)]],
                   device float* T [[buffer(6)]], constant RefP& p [[buffer(7)]], uint2 at [[thread_position_in_grid]]) {
    const uint e = expert[at.y], i = at.x;
    const float a = p.fp8 ? 1.0f : amax[e] / denominator[0];
    float g = 0, u = 0;
    for (uint c = 0; c < 2304; c++) {
        const float x = X[at.y / 8 * 2304 + c];
        g += x * weight(W, S, a, p.fp8, ulong(e) * 2304 + 2 * i, 2304, c);
        u += x * weight(W, S, a, p.fp8, ulong(e) * 2304 + 2 * i + 1, 2304, c);
    }
    T[at.y * 1152 + i] = tanh(g / 4) * 4 / (1 + exp(-g)) * tanh(u / 25) * 25;
}

kernel void ref_out(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
                    device const float* amax [[buffer(2)]], device const float* denominator [[buffer(3)]],
                    device const uint* expert [[buffer(4)]], device const float* share [[buffer(5)]],
                    device const float* T [[buffer(6)]], constant RefP& p [[buffer(7)]],
                    device float* Y [[buffer(8)]], uint2 at [[thread_position_in_grid]]) {
    float y = 0;
    for (uint k = 0; k < 8; k++) {
        const uint pair = at.y * 8 + k, e = expert[pair];
        const float a = p.fp8 ? 1.0f : amax[e] / denominator[0];
        float s = 0;
        for (uint c = 0; c < 1152; c++)
            s += T[pair * 1152 + c] * weight(W, S, a, p.fp8, ulong(e) * 2304 + at.x, 1152, c);
        y += share[pair] * s;
    }
    Y[at.y * 2304 + at.x] = y;
}
