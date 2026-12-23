#include "types.h"
#include <metal_stdlib>
using namespace metal;

constant bool MLP_STAGE [[function_constant(0)]]; // mix feeds the experts instead of attention
constant uint QUERIES [[function_constant(1)]];   // mixtures per row: 1, or 3 when q, k and v each have their own
constant bool MESSAGES [[function_constant(2)]];  // loop passes 2 and 3 read the previous pass
constant bool RESTARTS [[function_constant(3)]];  // the partial sum restarts with the arriving output
constant bool DYNAMIC [[function_constant(4)]]; // full-attention layers: per-token convolution taps, log-scaled queries
constant uint SOURCES [[function_constant(5)]]; // completed blocks before the partial sum
constant bool ARRIVES [[function_constant(6)]]; // the output of the stage before joins the partial sum

constant constexpr float EPS = 1e-6f;
constant constexpr float QK_CLIP = 22.627416997969522f, REL_CLIP = 8.0f;
constant constexpr float LOG_FLOOR = 8192.0f, LOG_ALPHA = 0.1f;
constant constexpr uint W = HIDDEN / 4;  // a row in elements of four values
constant constexpr uint GROUPS = W / 32; // SIMD groups that share a row, with one element per lane

#define UNROLL _Pragma("clang loop unroll(full)")

// Sums values over all threads that share a row, for every one of them. Lane i takes what SIMD group i found.
template <uint N> inline void total(thread float4* v, threadgroup float4* scratch, uint sg, uint lane) {
    UNROLL for (uint i = 0; i < N; i++) v[i] = simd_sum(v[i]);
    if (lane == 0) UNROLL for (uint i = 0; i < N; i++) scratch[sg * N + i] = v[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (uint i = 0; i < N; i++) v[i] = simd_sum(lane < GROUPS ? scratch[lane * N + i] : 0.0f);
}

// Causal convolution over the token's own branch: taps are ordered oldest first.
inline float4 conv4(device const half4* now, device const half4* saved, device const bfloat4* taps, constant int* prev,
                    uint row, uint width, uint c4, uint saved_at) {
    const float4 x = float4(now[row * width + c4]);
    float4 lag[3];
    for (uint l = 0; l < 3; l++) {
        const int at = prev[row * 3 + l];
        lag[l] = float4(at >= 0 ? now[uint(at) * width + c4] : saved[uint(~at) * (SAVE_WIDTH / 4) + saved_at / 4 + c4]);
    }
    const float4x4 w = transpose(
        float4x4(float4(taps[c4 * 4]), float4(taps[c4 * 4 + 1]), float4(taps[c4 * 4 + 2]), float4(taps[c4 * 4 + 3])));
    return w[3] * x + w[2] * lag[0] + w[1] * lag[1] + w[0] * lag[2] + x;
}

// One row: the convolved output of the stage before joins the partial sum, a learned mixture of the completed blocks
// and that sum follows, and then the layer norm, or the loop's message gates. One reduction is enough: a mixture is a
// weighted sum of the sources, so its length follows from their inner products.
kernel void mix(device const half4* base [[buffer(0)]], device half4* B [[buffer(1)]],
                device const float4* query [[buffer(2)]], device const bfloat4* norm0 [[buffer(3)]],
                device const bfloat4* norm1 [[buffer(4)]], device const bfloat4* norm2 [[buffer(5)]],
                device half4* gated [[buffer(6)]], device const float4* message_query [[buffer(7)]],
                device half4* X [[buffer(8)]], constant MixP& p [[buffer(9)]], constant Pass& pass [[buffer(10)]],
                device const half4* Y [[buffer(11)]], device const bfloat4* taps [[buffer(12)]],
                device half4* saved [[buffer(13)]], device half4* sum [[buffer(14)]],
                device float2* sizes [[buffer(15)]], threadgroup float4* scratch [[threadgroup(0)]],
                uint row [[threadgroup_position_in_grid]], uint c [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BLOCK = MAX_ROWS * W, MOST = 5;
    const uint at = row * W + c, last = SOURCES;
    const uint first = MLP_STAGE ? 3 : 0; // which of the q, k, v, mlp messages this stage uses
    const uint lanes = MESSAGES && !MLP_STAGE ? 3 : QUERIES;

    float4 source[MOST], bank[2] = {0, 0};
    source[last] = RESTARTS ? 0 : float4(base[at]);
    if (ARRIVES) {
        source[last] += conv4(Y, saved, taps, &pass.prev[0][0], row, W, c, p.saved) * 0.4472135954999579f;
        if (pass.save[row] >= 0) saved[uint(pass.save[row]) * (SAVE_WIDTH / 4) + p.saved / 4 + c] = Y[at];
        sum[at] = half4(source[last]);
    }
    float asked[3][MOST] = {}, inner[MOST][MOST] = {}, wanted[3][2] = {};
    UNROLL for (uint s = 0; s < MOST; s++) {
        if (s > last) continue;
        if (s < last) source[s] = float4(B[p.block[s] * BLOCK + at]);
        UNROLL for (uint q = 0; q < 3; q++) if (q < QUERIES) asked[q][s] = dot(query[q * W + c], source[s]);
        UNROLL for (uint t = 0; t <= s; t++) inner[s][t] = dot(source[s], source[t]);
    }
    if (MESSAGES) UNROLL for (uint b = 0; b < 2; b++) {
            bank[b] = float4(B[p.bank[b] * BLOCK + at]);
            UNROLL for (uint m = 0; m < 3; m++) if (m < lanes) wanted[m][b] =
                dot(message_query[(first + m) * W + c], bank[b]);
        }
    float4 sums[10];
    UNROLL for (uint s = 0; s < 5; s++) sums[s] = float4(asked[0][s], asked[1][s], asked[2][s], inner[s][0]);
    sums[5] = float4(inner[1][1], inner[2][1], inner[2][2], inner[3][1]);
    sums[6] = float4(inner[3][2], inner[3][3], inner[4][1], inner[4][2]);
    sums[7] = float4(inner[4][3], inner[4][4], wanted[0][0], wanted[0][1]);
    sums[8] = float4(wanted[1][0], wanted[1][1], wanted[2][0], wanted[2][1]);
    sums[9] = float4(dot(bank[0], bank[0]), dot(bank[0], bank[1]), dot(bank[1], bank[1]), 0);
    total<10>(sums, scratch, sg, lane);
    UNROLL for (uint s = 0; s < 5; s++) {
        UNROLL for (uint q = 0; q < 3; q++) asked[q][s] = sums[s][q];
        inner[s][0] = sums[s].w;
    }
    inner[1][1] = sums[5].x, inner[2][1] = sums[5].y, inner[2][2] = sums[5].z, inner[3][1] = sums[5].w;
    inner[3][2] = sums[6].x, inner[3][3] = sums[6].y, inner[4][1] = sums[6].z, inner[4][2] = sums[6].w;
    inner[4][3] = sums[7].x, inner[4][4] = sums[7].y;

    // The weights of the sources; that of the partial sum includes its normalisation.
    const float unit = rsqrt(inner[last][last] / HIDDEN + EPS);
    float weight[3][MOST], size[3];
    UNROLL for (uint q = 0; q < 3; q++) {
        if (q >= QUERIES) continue;
        float top = -INFINITY, all = 0, square = 0;
        UNROLL for (uint s = 0; s < MOST; s++) {
            if (s > last) continue;
            weight[q][s] = asked[q][s] * (s == last ? unit : 1.0f) / 48.0f;
            top = max(top, weight[q][s]);
        }
        UNROLL for (uint s = 0; s < MOST; s++) {
            if (s > last) continue;
            weight[q][s] = exp(weight[q][s] - top);
            all += weight[q][s];
        }
        UNROLL for (uint s = 0; s < MOST; s++) {
            if (s > last) continue;
            weight[q][s] *= (s == last ? unit : 1.0f) / all;
            UNROLL for (uint t = 0; t <= s; t++) square +=
                (s == t ? 1.0f : 2.0f) * weight[q][s] * weight[q][t] * inner[s][t];
        }
        size[q] = sqrt(square / HIDDEN + EPS);
        UNROLL for (uint s = 0; s < MOST; s++) if (s <= last) weight[q][s] /= size[q];
    }
    float2 share[3];
    if (MESSAGES) UNROLL for (uint m = 0; m < 3; m++) {
            if (m >= lanes) continue;
            const float2 w = m == 0 ? sums[7].zw : m == 1 ? sums[8].xy : sums[8].zw;
            const float a = 1.0f / (1.0f + exp((w.y - w.x) / 48.0f)), b = 1.0f - a;
            const float length = sqrt((a * a * sums[9].x + 2 * a * b * sums[9].y + b * b * sums[9].z) / HIDDEN + EPS);
            share[m] = float2(a, b) / length;
            if (c == 0) sizes[m * MAX_ROWS + row] = float2(size[QUERIES == 1 ? 0 : m], length);
        }

    if (p.store != ~0u) B[p.store * BLOCK + at] = half4(source[last] * unit);
    UNROLL for (uint q = 0; q < 3; q++) {
        if (q >= QUERIES) continue;
        float4 v = 0;
        UNROLL for (uint s = 0; s < MOST; s++) if (s <= last) v += weight[q][s] * source[s];
        if (!MESSAGES) X[q * BLOCK + at] = half4(v * float4((q == 0 ? norm0 : q == 1 ? norm1 : norm2)[c]));
        // The gates depend on the unit-RMS input and message, side by side; `blend` applies them.
        else
            UNROLL for (uint m = 0; m < 3; m++) if (m < lanes && (QUERIES == 1 || m == q))
                gated[(m * MAX_ROWS + row) * 2 * W + c] = half4(v);
    }
    if (MESSAGES)
        UNROLL for (uint m = 0; m < 3; m++) if (m < lanes) gated[((m * MAX_ROWS + row) * 2 + 1) * W + c] =
            half4(share[m].x * bank[0] + share[m].y * bank[1]);
}

// (1 - tanh(forget)) * input + tanh(gain) * message, then the layer norm, for one input or for q, k and v.
kernel void blend(device const half4* gated [[buffer(0)]], device const float2* sizes [[buffer(1)]],
                  device const half4* gates [[buffer(2)]], device const bfloat4* norm0 [[buffer(3)]],
                  device const bfloat4* norm1 [[buffer(4)]], device const bfloat4* norm2 [[buffer(5)]],
                  device half4* X [[buffer(6)]], constant uint& lanes [[buffer(7)]],
                  threadgroup float4* scratch [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
                  uint c [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    float4 v[3], squares[1] = {0};
    for (uint m = 0; m < lanes; m++) {
        const float2 size = sizes[m * MAX_ROWS + row];
        device const half4* in = gated + (m * MAX_ROWS + row) * 2 * W + c;
        device const half4* gate = gates + (row * lanes + m) * 2 * W + c;
        v[m] = (1.0f - tanh(float4(gate[W]))) * size.x * float4(in[0]) + tanh(float4(gate[0])) * size.y * float4(in[W]);
        squares[0][m] = dot(v[m], v[m]);
    }
    total<1>(squares, scratch, sg, lane);
    for (uint m = 0; m < lanes; m++) {
        const float s = rsqrt(squares[0][m] / HIDDEN + EPS);
        X[(m * MAX_ROWS + row) * W + c] = half4(v[m] * s * float4((m == 0 ? norm0 : m == 1 ? norm1 : norm2)[c]));
    }
}

// The last output of a loop pass joins the partial sum, whose unit-RMS copy the next pass reads as a message.
kernel void close_loop(device const half4* base [[buffer(0)]], device half4* B [[buffer(1)]],
                       constant Pass& pass [[buffer(10)]], device const half4* Y [[buffer(11)]],
                       device const bfloat4* taps [[buffer(12)]], device half4* saved [[buffer(13)]],
                       threadgroup float4* scratch [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
                       uint c [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint at = row * W + c;
    const float4 h =
        float4(base[at]) + conv4(Y, saved, taps, &pass.prev[0][0], row, W, c, SAVE_MLP) * 0.4472135954999579f;
    if (pass.save[row] >= 0) saved[uint(pass.save[row]) * (SAVE_WIDTH / 4) + SAVE_MLP / 4 + c] = Y[at];
    float4 s[1] = {dot(h, h)};
    total<1>(s, scratch, sg, lane);
    B[at] = half4(h * rsqrt(s[0].x / HIDDEN + EPS));
}

kernel void copy(device const half4* from [[buffer(0)]], device float4* to [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    to[i] = float4(from[i]);
}

// The target's states that the drafter reads: T is [row][tap][HIDDEN].
kernel void tap(device const half4* H [[buffer(0)]], device half4* T [[buffer(1)]], constant uint& which [[buffer(2)]],
                uint2 at [[thread_position_in_grid]]) {
    T[(at.y * 4 + which) * W + at.x] = half4(H[at.y * W + at.x]);
}
kernel void tap_output(device const half4* X [[buffer(0)]], device half4* T [[buffer(1)]],
                       constant uint& which [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    T[(at.y * 4 + which) * W + at.x] = X[at.y * W + at.x];
}

// After a tree pass, the keys and values of the accepted branch close ranks. One lane moves one column of one head,
// for all rows at once, since a row's place may still hold another one.
kernel void compact(device half4* KV [[buffer(0)]], constant Pass& pass [[buffer(1)]], constant AttnP& p [[buffer(2)]],
                    uint2 at [[thread_position_in_grid]]) {
    half4 kept[SAVE_ROWS];
    device half4* head = KV + ulong(at.y) * p.cap * 32 + at.x;
    for (uint i = 0; i < pass.moves; i++) {
        const uint from = pass.move_from[i];
        kept[i] = head[ulong(p.window ? from % p.cap : from) * 32];
    }
    for (uint i = 0; i < pass.moves; i++) {
        const uint to = pass.move_to + i;
        head[ulong(p.window ? to % p.cap : to) * 32] = kept[i];
    }
}

kernel void embed(device const bfloat4* E [[buffer(0)]], device const bfloat4* norm [[buffer(1)]],
                  device half4* H [[buffer(2)]], constant Pass& pass [[buffer(3)]],
                  threadgroup float4* scratch [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
                  uint c [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const float4 e = float4(E[ulong(pass.token[row]) * W + c]);
    float4 s[1] = {dot(e, e)};
    total<1>(s, scratch, sg, lane);
    H[row * W + c] = half4(e * rsqrt(s[0].x / HIDDEN + EPS) * float4(norm[c]));
}

// Clips and scales q and the relative states; convolves, normalises and stores k and v. One SIMD group per key head.
kernel void qkv(device const half4* P [[buffer(0)]], device const bfloat4* q_scale [[buffer(6)]],
                device const bfloat4* r_scale [[buffer(7)]], device const bfloat* k_taps [[buffer(8)]],
                device const bfloat* v_taps [[buffer(9)]], device half4* Q [[buffer(10)]],
                device half4* R [[buffer(11)]], device half4* K [[buffer(12)]], device half4* V [[buffer(13)]],
                device half4* saved [[buffer(14)]], constant Pass& pass [[buffer(15)]],
                constant AttnP& p [[buffer(16)]], uint2 at [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
    const uint row = at.x, g = at.y, c4 = g * 32 + lane, width = p.width / 4;
    device const half4 *PK = P + P_K / 4, *PV = P + P_V / 4, *mine = P + row * width;
    const float tau = DYNAMIC ? 1.0f + LOG_ALPHA * log(max(float(pass.pos[row] + 1) / LOG_FLOOR, 1.0f)) : 1.0f;
    for (uint i = 0; i < HEADS / KV_HEADS; i++) {
        const uint head = g * (HEADS / KV_HEADS) + i;
        const float4 q = float4(mine[P_Q / 4 + head * 32 + lane]) * float4(q_scale[head * 32 + lane]);
        const float nq = sqrt(simd_sum(dot(q, q)));
        Q[(row * HEADS + head) * 32 + lane] = half4(q * (min(QK_CLIP / (nq + EPS), 1.0f) * tau));
        float4 r = 0;
        if (lane < REL_DIM / 4) r = float4(mine[P_R / 4 + head * 4 + lane]) * float4(r_scale[head * 4 + lane]);
        const float nr = sqrt(simd_sum(dot(r, r)));
        if (lane < REL_DIM / 4)
            R[(row * HEADS + head) * 4 + lane] = half4(r * (min(REL_CLIP / (nr + EPS), 1.0f) * tau));
    }
    float4 k, v;
    if (DYNAMIC) {
        // Taps are ordered by distance and shared within a head, plus a static part per channel.
        const float4 dk = float4(mine[P_DK / 4 + g]), dv = float4(mine[P_DV / 4 + g]);
        const float4 k0 = float4(PK[row * width + c4]), v0 = float4(PV[row * width + c4]);
        device const bfloat4* ks = (device const bfloat4*)k_taps + c4;
        device const bfloat4* vs = (device const bfloat4*)v_taps + c4;
        k = k0 + k0 * (float4(ks[0]) + dk[0]);
        v = v0 + v0 * (float4(vs[0]) + dv[0]);
        for (uint l = 0; l < 3; l++) {
            const int from = pass.prev[row][l];
            const uint s = uint(~from) * (SAVE_WIDTH / 4) + c4;
            k += float4(from >= 0 ? PK[uint(from) * width + c4] : saved[s + SAVE_K / 4]) *
                 (float4(ks[(l + 1) * 256]) + dk[l + 1]);
            v += float4(from >= 0 ? PV[uint(from) * width + c4] : saved[s + SAVE_V / 4]) *
                 (float4(vs[(l + 1) * 256]) + dv[l + 1]);
        }
        k /= 3.0f;
    } else {
        k = conv4(PK, saved, (device const bfloat4*)k_taps, &pass.prev[0][0], row, width, c4, SAVE_K) *
            0.4472135954999579f;
        v = conv4(PV, saved, (device const bfloat4*)v_taps, &pass.prev[0][0], row, width, c4, SAVE_V);
    }
    if (pass.save[row] >= 0) {
        const uint s = uint(pass.save[row]) * (SAVE_WIDTH / 4) + c4;
        saved[s + SAVE_K / 4] = PK[row * width + c4];
        saved[s + SAVE_V / 4] = PV[row * width + c4];
    }
    // The value norm makes the convolution's constant factor irrelevant, up to an epsilon.
    v *= DYNAMIC ? 1.0f / 3.0f : 0.4472135954999579f;
    k *= min(QK_CLIP / (sqrt(simd_sum(dot(k, k))) + EPS), 1.0f);
    v *= rsqrt(simd_sum(dot(v, v)) / HEAD_DIM + EPS);
    const uint phys = p.window ? (pass.base + row) % p.cap : pass.base + row;
    const ulong to = (ulong(g) * p.cap + phys) * 32 + lane;
    K[to] = half4(k);
    V[to] = half4(v);
}
