#include "types.h"
#include <metal_stdlib>
using namespace metal;

constant constexpr float EPS = 1e-6f;
constant constexpr uint W = HIDDEN / 4, RMS_GROUPS = 9;

// Sum over a whole threadgroup of 288.
inline float row_sum(float v, threadgroup float* scratch, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = 0;
    for (uint s = 0; s < RMS_GROUPS; s++) v += scratch[s];
    return v;
}

// Rotary embedding of a 128-wide head split over 32 lanes: channel j turns with channel j + 64.
inline float4 rope(float4 x, uint position, uint lane, float turn) {
    const float4 other = simd_shuffle(x, lane ^ 16);
    const float4 j = float4((lane & 15) * 4) + float4(0, 1, 2, 3);
    const float4 angle = float(position) * exp2(j * turn);
    float4 c;
    const float4 s = sincos(angle, c);
    return lane < 16 ? x * c - other * s : other * s + x * c;
}

// Learned mixture of the target's hidden states, normalised, for rows of context.
kernel void context_norm(device const half4* F [[buffer(0)]], device const bfloat4* norm [[buffer(1)]],
                         device half4* X [[buffer(2)]], threadgroup float* scratch [[threadgroup(0)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint at = row * W + tid * 2;
    const float4 a = float4(F[at]), b = float4(F[at + 1]);
    const float s = rsqrt(row_sum(dot(a, a) + dot(b, b), scratch, sg, lane) / HIDDEN + EPS);
    X[at] = half4(a * s * float4(norm[tid * 2]));
    X[at + 1] = half4(b * s * float4(norm[tid * 2 + 1]));
}

inline float4 unit_head(float4 x, device const bfloat4* norm, uint lane) {
    return x * rsqrt(simd_sum(dot(x, x)) / HEAD_DIM + EPS) * float4(norm[lane]);
}

// Keys and values of the context for `count` layers: `first` and every second one after it. KV is [row][layer][k, v]
// [1024] and starts `skip` rows after the first new one.
kernel void context_store(device const half4* KV [[buffer(0)]], device const bfloat4* norms [[buffer(1)]],
                          device half4* K [[buffer(2)]], device half4* V [[buffer(3)]],
                          constant DraftPass& p [[buffer(4)]], constant DraftStore& s [[buffer(5)]],
                          uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = at.x, i = at.y / KV_HEADS, g = at.y % KV_HEADS, layer = s.first + 2 * i;
    device const half4* in = KV + (row * s.count + i) * 512 + g * 32 + lane;
    constant DraftLayer& l = p.layer[layer];
    const uint position = p.base + s.skip + row, to = (l.start + g * l.cap + position % l.cap) * 32 + lane;
    K[to] = half4(rope(unit_head(float4(in[0]), norms + layer * 32, lane), position, lane, l.turn));
    V[to] = in[256];
}

kernel void draft_embed(device const bfloat4* E [[buffer(0)]], device const bfloat4* embed_norm [[buffer(1)]],
                        device const bfloat4* norm [[buffer(2)]], device float4* H [[buffer(3)]],
                        device half4* X [[buffer(4)]], constant DraftPass& p [[buffer(5)]],
                        threadgroup float* scratch [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint c = tid * 2;
    device const bfloat4* e = E + ulong(row ? uint(MASK_TOKEN) : p.anchor) * W + c;
    float4 h[2] = {float4(e[0]), float4(e[1])};
    float s = rsqrt(row_sum(dot(h[0], h[0]) + dot(h[1], h[1]), scratch, sg, lane) / HIDDEN + EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; i++) {
        h[i] *= s * float4(embed_norm[c + i]);
        H[row * W + c + i] = h[i];
    }
    s = rsqrt(row_sum(dot(h[0], h[0]) + dot(h[1], h[1]), scratch, sg, lane) / HIDDEN + EPS);
    for (uint i = 0; i < 2; i++) X[row * W + c + i] = half4(h[i] * s * float4(norm[c + i]));
}

// Two-tap causal convolution inside the block. D is [row][before, after][tap][144], base [before, after][tap][2304].
inline float4 conv2(device const half4* X, device const half* D, device const bfloat4* base, uint row, uint c4,
                    uint stage) {
    device const half* d = D + (row * 2 + stage) * 2 * DRAFT_GROUPS + c4 / 4;
    device const bfloat4* b = base + stage * 2 * W + c4;
    const float4 now = float4(X[row * W + c4]), before = row ? float4(X[(row - 1) * W + c4]) : 0;
    return (float4(b[0]) + d[0]) * now + (float4(b[W]) + d[DRAFT_GROUPS]) * before;
}
kernel void draft_conv(device const half4* X [[buffer(0)]], device const half* D [[buffer(1)]],
                       device const bfloat4* base [[buffer(2)]], device half4* Y [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]]) {
    Y[at.y * W + at.x] = half4(conv2(X, D, base, at.y, at.x, 0));
}

// Adds a sublayer's convolved output and normalises for what comes next.
kernel void draft_join(device const half4* O [[buffer(0)]], device const half* D [[buffer(1)]],
                       device const bfloat4* base [[buffer(2)]], device float4* H [[buffer(3)]],
                       device const bfloat4* norm [[buffer(4)]], device half4* X [[buffer(5)]],
                       threadgroup float* scratch [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint c = tid * 2;
    float4 h[2];
    for (uint i = 0; i < 2; i++) {
        h[i] = H[row * W + c + i] + conv2(O, D, base, row, c + i, 1);
        H[row * W + c + i] = h[i];
    }
    const float s = rsqrt(row_sum(dot(h[0], h[0]) + dot(h[1], h[1]), scratch, sg, lane) / HIDDEN + EPS);
    for (uint i = 0; i < 2; i++) X[row * W + c + i] = half4(h[i] * s * float4(norm[c + i]));
}

// Normalises and rotates; the block's keys go into the ring after the context, where accepted tokens replace them.
kernel void draft_qkv(device const half4* P [[buffer(0)]], device const bfloat4* q_norm [[buffer(1)]],
                      device const bfloat4* k_norm [[buffer(2)]], device half4* Q [[buffer(3)]],
                      device half4* K [[buffer(4)]], device half4* V [[buffer(5)]], constant DraftPass& p [[buffer(6)]],
                      constant uint& layer [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint OUT = (DRAFT_HEADS + 2 * KV_HEADS) * 32;
    const uint row = at.x, position = p.position + row;
    constant DraftLayer& l = p.layer[layer];
    device const half4* in = P + row * OUT + lane;
    if (at.y < DRAFT_HEADS) {
        Q[(row * DRAFT_HEADS + at.y) * 32 + lane] =
            half4(rope(unit_head(float4(in[at.y * 32]), q_norm, lane), position, lane, l.turn));
        return;
    }
    const uint g = at.y - DRAFT_HEADS, to = (l.start + g * l.cap + position % l.cap) * 32 + lane;
    K[to] = half4(rope(unit_head(float4(in[(DRAFT_HEADS + g) * 32]), k_norm, lane), position, lane, l.turn));
    V[to] = in[(DRAFT_HEADS + KV_HEADS + g) * 32];
}

// Adds up the parts of the keys that `attend_block` has worked on.
kernel void draft_heads(device const float4* part [[buffer(0)]], device const float* mass [[buffer(1)]],
                        device half4* O [[buffer(2)]], constant uint& splits [[buffer(3)]],
                        uint2 at [[thread_position_in_grid]]) {
    float4 v = 0;
    float sum = 0;
    for (uint s = 0; s < splits; s++) {
        v += part[(at.y * splits + s) * 32 + at.x];
        sum += mass[at.y * splits + s];
    }
    O[at.y * 32 + at.x] = half4(v / sum);
}

kernel void draft_gate(device const half4* P [[buffer(0)]], device half4* Y [[buffer(1)]],
                       uint2 at [[thread_position_in_grid]]) {
    device const half4* row = P + at.y * (2 * DRAFT_INNER / 4) + at.x;
    const float4 g = float4(row[0]), u = float4(row[DRAFT_INNER / 4]);
    Y[at.y * (DRAFT_INNER / 4) + at.x] = half4(g / (1.0f + exp(-g)) * u);
}

// Scores of all candidates after each possible predecessor: [depth][predecessor][candidate].
kernel void draft_table(device const uint* token [[buffer(0)]], device const float* raw [[buffer(1)]],
                        device const half4* Z [[buffer(2)]], device const bfloat4* after [[buffer(3)]],
                        device const bfloat4* of [[buffer(4)]], device float* table [[buffer(5)]],
                        constant DraftPass& p [[buffer(6)]], uint at [[thread_position_in_grid]]) {
    const uint depth = at / (DRAFT_TOP * DRAFT_TOP), from = at / DRAFT_TOP % DRAFT_TOP, to = at % DRAFT_TOP;
    const uint previous = depth ? token[(depth - 1) * DRAFT_TOP + from] : p.anchor;
    device const bfloat4 *a = after + ulong(previous) * (DRAFT_RANK / 4),
                         *b = of + ulong(token[depth * DRAFT_TOP + to]) * (DRAFT_RANK / 4);
    float s = raw[depth * DRAFT_TOP + to];
    for (uint i = 0; i < DRAFT_RANK / 4; i++)
        s += dot(float4(a[i]) * float4(Z[depth * (DRAFT_RANK / 4) + i]), float4(b[i]));
    table[at] = 30.0f * tanh(s / 30.0f);
}
