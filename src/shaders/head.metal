#include "types.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// The output head in two stages. `screen` estimates the logits of all tokens from 2,432 bits per token: the signs of
// its vector, and 4 bits for each coordinate along the few axes that hold half the energy of the output states. The
// latter also undo what the signs get wrong along these axes, and scales make the estimate right on average for states
// that favour the token. `finish` then computes the exact logits of the KEEP tokens that look best and sorts them.

#define UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint KEEP = 128, AXES = 128;
constant constexpr uint SIGNS = HIDDEN / 128, FINE = AXES / 32; // steps of 128 signs and of 32 coordinates
constant constexpr uint TILES = 3, SPAN = TILES * 32, BLOCKS = (VALID_TOKENS + SPAN - 1) / SPAN;

struct Block { // SPAN tokens in the order of the matrix registers; an element of a word belongs to one token
    uint4 sign[SIGNS][TILES][32], fine[FINE][TILES][32];
    half4 scale[2][SPAN / 4]; // of the signs and of the coordinates
};
struct State { // what turns the integer products of a row into logits
    float sign, fine;
    int signs, fines; // sums of its inputs
};
struct HeadP {
    uint rows, seed, count; // tokens to write per row
    float temperature;      // 0: no noise
};

// 16 rows times 32 tokens, 32 columns at a time, with both operands in registers. Of every 8 rows and 16 columns a lane
// holds four consecutive columns of one row (`head_layout` checks this). Integers are twice as fast as halves.
using Unit =
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup>;
using Bytes = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
inline uint lane_row(uint lane) {
    return (lane >> 2 & 4) | (lane >> 1 & 3);
}
inline uint lane_quad(uint lane) {
    return (lane & 1) | (lane >> 2 & 2);
}
inline uint lane_of(uint row, uint quad) {
    return (quad & 1) | (row & 3) << 1 | (quad & 2) << 2 | (row & 4) << 2;
}

// Writes 1 if the matrix registers are laid out as assumed here; Metal leaves the layout to the implementation.
kernel void head_layout(device uint* ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    Unit unit;
    const auto x = unit.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    const auto w = unit.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    const auto y = unit.template get_destination_cooperative_tensor<Bytes, Bytes, int>();
    const uint row = lane_row(lane), col = lane_quad(lane) * 4;
    bool good = x.get_capacity() == 16 && w.get_capacity() == 32 && y.get_capacity() == 16;
    for (uint i = 0; i < 32 && good; i++) {
        const auto b = w.get_multidimensional_index(i);
        good &= uint(b[0]) == col + i / 16 * 16 + i % 4 && uint(b[1]) == row + i / 4 % 4 * 8;
        if (i >= 16) continue;
        const auto a = x.get_multidimensional_index(i), c = y.get_multidimensional_index(i);
        good &= uint(a[0]) == col + i / 8 * 16 + i % 4 && uint(a[1]) == row + i / 4 % 2 * 8;
        good &= uint(c[0]) == col + i / 8 * 16 + i % 4 && uint(c[1]) == row + i / 4 % 2 * 8;
    }
    const bool all = simd_all(good);
    if (lane == 0) *ok = all;
}

// Encodes one token per SIMD group. `weight` is the energy of the states along each axis, and `energy` what they have
// beyond the axes in each column.
kernel void encode_token(device const bfloat4* W [[buffer(0)]], device const char4* axis [[buffer(1)]],
                         device const float* unit [[buffer(2)]], device const float* weight [[buffer(3)]],
                         device const float4* energy [[buffer(4)]], device Block* out [[buffer(5)]],
                         uint token [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint QUADS = HIDDEN / 128; // that a lane holds of a vector
    if (token >= VALID_TOKENS) return;
    W += ulong(token) * (HIDDEN / 4);
    axis += lane;
    // What the axes leave of the vector, its signs, and their scale. Words are stored through a scalar pointer: to
    // assign one element of a vector writes all of it, and other tokens own the rest.
    float4 rest[QUADS];
    UNROLL for (uint i = 0; i < QUADS; i++) rest[i] = float4(W[i * 32 + lane]);
    for (uint a = 0; a < AXES; a++) {
        device const char4* v = axis + a * (HIDDEN / 4);
        float along = 0;
        for (uint i = 0; i < QUADS; i++) along += dot(float4(W[i * 32 + lane]), float4(v[i * 32]));
        along = simd_sum(along) * unit[a] * unit[a];
        for (uint i = 0; i < QUADS; i++) rest[i] -= along * float4(v[i * 32]);
    }
    float square = 0, size = 0;
    for (uint i = 0; i < QUADS; i++) {
        const float4 e = energy[i * 32 + lane] * abs(rest[i]);
        square += dot(e, abs(rest[i]));
        size += dot(e, float4(1));
    }
    const float sign = simd_sum(square) / simd_sum(size);
    device Block& block = out[token / SPAN];
    const uint at = token % SPAN, tile = at / 32, row = at % 8, part = at % 32 / 8;
    for (uint g = 0; g < SIGNS; g++) {
        const uint4 bits = uint4(rest[g] >= 0) << (uint4(0, 8, 16, 24) + lane / 8 * 2 + lane / 4 % 2);
        const uint mine = bits.x | bits.y | bits.z | bits.w;
        UNROLL for (uint quad = 0; quad < 4; quad++) {
            const uint word = simd_or(lane % 4 == quad ? mine : 0);
            if (lane == 0) ((device uint*)&block.sign[g][tile][lane_of(row, quad)])[part] = word;
        }
    }
    // The coordinates of what the signs get wrong: odd integers from -15 to 15, with the scale of least weighted error.
    float u[FINE], e[FINE], total = 0, whole = 0;
    for (uint a = 0; a < AXES; a++) {
        device const char4* v = axis + a * (HIDDEN / 4);
        float along = 0;
        for (uint i = 0; i < QUADS; i++)
            along +=
                dot(float4(W[i * 32 + lane]) - select(float4(-sign), float4(sign), rest[i] >= 0), float4(v[i * 32]));
        along = simd_sum(along) * unit[a];
        if (a % 32 != lane) continue;
        u[a / 32] = along;
        e[a / 32] = weight[a];
        total += weight[a] * along * along;
        whole += weight[a];
    }
    const float rms = sqrt(simd_sum(total) / simd_sum(whole));
    float fine = rms, least = INFINITY;
    for (uint k = 0; k < 16; k++) {
        const float guess = rms * 0.08f * pow(1.16f, float(k));
        float uq = 0, qq = 0;
        for (uint i = 0; i < FINE; i++) {
            const float q = clamp(2 * floor(u[i] / (2 * guess)) + 1, -15.0f, 15.0f);
            uq += e[i] * u[i] * q;
            qq += e[i] * q * q;
        }
        uq = simd_sum(uq);
        const float error = -uq * uq / simd_sum(qq); // plus a constant, with the scale uq / qq
        if (error < least) {
            least = error;
            fine = guess;
        }
    }
    float uq = 0, qq = 0;
    for (uint i = 0; i < FINE; i++) {
        const float q = clamp(2 * floor(u[i] / (2 * fine)) + 1, -15.0f, 15.0f);
        uq += e[i] * u[i] * q;
        qq += e[i] * q * q;
        const uint mine = uint((q + 15) / 2) << (lane % 4 * 8 + lane / 16 * 4);
        UNROLL for (uint quad = 0; quad < 4; quad++) {
            const uint word = simd_or(lane / 4 % 4 == quad ? mine : 0);
            if (lane == 0) ((device uint*)&block.fine[i][tile][lane_of(row, quad)])[part] = word;
        }
    }
    fine = simd_sum(uq) / simd_sum(qq);
    if (lane > 0) return;
    ((device half*)block.scale[0])[at] = half(sign);
    ((device half*)block.scale[1])[at] = half(fine);
}

// Rounds one row of x and its coordinates along the axes to int8.
kernel void prepare(device const half4* X [[buffer(0)]], device const char4* axis [[buffer(1)]],
                    device const float* unit [[buffer(2)]], device char4* x [[buffer(3)]],
                    device char4* z [[buffer(4)]], device State* state [[buffer(5)]],
                    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint QUADS = HIDDEN / 4, GROUPS = QUADS / 32; // a thread per quad
    threadgroup float along[AXES], most[GROUPS];
    threadgroup int sum[GROUPS];
    X += row * QUADS;
    const float4 mine = float4(X[tid]);
    const float4 size = abs(mine);
    most[sg] = simd_max(max(max(size.x, size.y), max(size.z, size.w)));
    for (uint a = sg; a < AXES; a += GROUPS) {
        float s = 0;
        for (uint i = lane; i < QUADS; i += 32) s += dot(float4(X[i]), float4(axis[a * QUADS + i]));
        s = simd_sum(s) * unit[a];
        if (lane == 0) along[a] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = 1e-6f, fine = 1e-6f;
    for (uint s = 0; s < GROUPS; s++) scale = max(scale, most[s]);
    for (uint a = 0; a < AXES; a++) fine = max(fine, abs(along[a]));
    scale /= 127;
    fine /= 127;
    const int4 v = int4(rint(mine / scale));
    x[row * QUADS + tid] = char4(v);
    const int s = simd_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) sum[sg] = s;
    if (tid < AXES / 4) {
        const uint a = tid * 4;
        z[row * (AXES / 4) + tid] = char4(rint(float4(along[a], along[a + 1], along[a + 2], along[a + 3]) / fine));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid > 0) return;
    State out = {scale, fine, 0, 0};
    for (uint i = 0; i < GROUPS; i++) out.signs += sum[i];
    for (uint a = 0; a < AXES; a++) out.fines += int(rint(along[a] / fine));
    state[row] = out;
}

inline float cap(float v) {
    return 30.0f * tanh(v / 30.0f);
}
// Gumbel noise from a hash of (seed, position, token). The drafter adds the same noise to its scores, so both models
// tend to pick the same token even when sampling. src/noise.hpp is the CPU's copy.
inline float gumbel(uint seed, uint position, uint token) {
    uint x = (position * 0x9E3779B1u) ^ (token * 0x85EBCA77u + seed);
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x ^= x >> 16;
    const float u = (float(x) + 0.5f) * 0x1p-32f * (1.0f - 0x1p-24f);
    // -log(1 - u), which log() alone would lose for small u.
    return -log(u < 0x1p-10f ? u * (1.0f + u * (0.5f + u / 3.0f)) : -log(1.0f - u));
}

// Registers cannot form an array: one name for the sums of each tile.
#define EACH_TILE(DO) DO(0, y0) DO(1, y1) DO(2, y2)

// Estimates the logits of a block of tokens for up to 16 rows, with the noise of sampling if there is any, and the
// largest of them.
kernel void screen(device const Block* codes [[buffer(0)]], device const char4* X [[buffer(1)]],
                   device const char4* Z [[buffer(2)]], device const State* state [[buffer(3)]],
                   device half4* score [[buffer(4)]], device half* top [[buffer(5)]], constant HeadP& p [[buffer(6)]],
                   device const uint* position [[buffer(7)]], uint at [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = lane_row(lane), quad = lane_quad(lane);
    device const Block& block = codes[at];
    Unit unit;
    auto x = unit.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto w = unit.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
#define DECLARE(N, Y) auto Y = unit.template get_destination_cooperative_tensor<Bytes, Bytes, int>();
    EACH_TILE(DECLARE)
    float4 sum[TILES][4];
    const uint rows[2] = {min(row, p.rows - 1), min(row + 8, p.rows - 1)}; // beyond the last: not stored
    UNROLL for (uint i = 0; i < 16; i++) x[i] = 0;
    UNROLL for (uint kind = 0; kind < 2; kind++) {
#define CLEAR(N, Y) UNROLL for (uint i = 0; i < 16; i++) Y[i] = 0;
        EACH_TILE(CLEAR)
        const uint steps = kind ? 1 : 4; // of 32 columns in a word
        for (uint g = 0; g < (kind ? FINE : SIGNS); g++) {
            uint4 c[TILES];
            UNROLL for (uint n = 0; n < TILES; n++) c[n] = (kind ? block.fine : block.sign)[g][n][lane];
            UNROLL for (uint s = 0; s < steps; s++) {
                UNROLL for (uint b = 0; b < 2; b++) {
                    if (b && p.rows <= 8) continue;
                    device const char4* from =
                        (kind ? Z + rows[b] * (AXES / 4) : X + rows[b] * (HIDDEN / 4)) + (g * steps + s) * 8 + quad;
                    UNROLL for (uint h = 0; h < 2; h++) {
                        const char4 v = from[h * 4];
                        UNROLL for (uint i = 0; i < 4; i++) x[h * 8 + b * 4 + i] = v[i];
                    }
                }
#define ADD(N, Y)                                                                                                      \
    UNROLL for (uint h = 0; h < 2; h++) UNROLL for (uint t = 0; t < 4; t++) {                                          \
        const char4 v = as_type<char4>(kind ? c[N][t] >> h * 4 & 0x0F0F0F0F : c[N][t] >> (s * 2 + h) & 0x01010101);    \
        UNROLL for (uint i = 0; i < 4; i++) w[h * 16 + t * 4 + i] = v[i];                                              \
    }                                                                                                                  \
    unit.run(x, w, Y);
                EACH_TILE(ADD)
            }
        }
        // The codes c >= 0 stand for the odd numbers 2c - 1 and 2c - 15.
        UNROLL for (uint i = 0; i < 4; i++) {
            const State from = state[rows[i % 2]];
            const int most = kind ? 15 * from.fines : from.signs;
#define TAKE(N, Y)                                                                                                     \
    {                                                                                                                  \
        const float4 v = float4(int4(Y[i * 4], Y[i * 4 + 1], Y[i * 4 + 2], Y[i * 4 + 3]) * 2 - most) *                 \
                         float4(block.scale[kind][N * 8 + quad + i / 2 * 4]) * (kind ? from.fine : from.sign);         \
        sum[N][i] = kind ? sum[N][i] + v : v;                                                                          \
    }
            EACH_TILE(TAKE)
        }
    }
    half most[2] = {-INFINITY, -INFINITY};
    UNROLL for (uint n = 0; n < TILES; n++) UNROLL for (uint i = 0; i < 4; i++) {
        const uint b = i % 2, r = row + b * 8, col = at * (SPAN / 4) + n * 8 + quad + i / 2 * 4;
        if (r >= p.rows) continue;
        float4 v = sum[n][i];
        if (p.temperature > 0)
            UNROLL for (uint j = 0; j < 4; j++) v[j] =
                cap(v[j]) + p.temperature * gumbel(p.seed, position[r] + 1, col * 4 + j);
        const half4 s = select(half4(v), half4(-INFINITY), col * 4 + uint4(0, 1, 2, 3) >= uint(VALID_TOKENS));
        score[r * (BLOCKS * SPAN / 4) + col] = s;
        most[b] = max(most[b], max(max(s.x, s.y), max(s.z, s.w)));
    }
    UNROLL for (uint b = 0; b < 2; b++) { // over the four lanes of a row
        most[b] = max(most[b], simd_shuffle_xor(most[b], 1));
        most[b] = max(most[b], simd_shuffle_xor(most[b], 8));
        if (quad == 0 && row + b * 8 < p.rows) top[(row + b * 8) * BLOCKS + at] = most[b];
    }
}

// Picks the KEEP best estimates of a row, or slightly fewer: whole bins only, so that the choice does not depend on
// the order of the threads. Then their exact logits, best first, and the token that follows the row.
kernel void finish(device const bfloat4* W [[buffer(0)]], device const half4* X [[buffer(1)]],
                   device const half4* score [[buffer(2)]], device const half* top [[buffer(3)]],
                   device uint* token [[buffer(4)]], device float* logit [[buffer(5)]],
                   device uint* chosen [[buffer(6)]], constant HeadP& p [[buffer(7)]],
                   device const uint* position [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    // 16 bins per unit of the logits. Raw ones may lie far apart: up to twice the length of the state, about 200.
    constexpr uint THREADS = 512, GROUPS = THREADS / 32, EACH = 8, BINS = THREADS * EACH, PER_UNIT = 16;
    threadgroup atomic_uint bins[BINS], size;
    threadgroup uint list[KEEP], before[GROUPS];
    threadgroup float value[KEEP], key[KEEP], best[GROUPS];
    score += row * (BLOCKS * SPAN / 4);
    top += row * BLOCKS;
    X += row * (HIDDEN / 4);

    float most = -INFINITY;
    for (uint b = tid; b < BLOCKS; b += THREADS) most = max(most, float(top[b]));
    most = simd_max(most);
    if (lane == 0) best[sg] = most;
    for (uint i = 0; i < EACH; i++) atomic_store_explicit(bins + tid * EACH + i, 0, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&size, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < GROUPS; s++) most = max(most, best[s]);
    float floor = most - float(BINS / PER_UNIT);
    for (uint b = sg; b < BLOCKS; b += GROUPS) {
        if (top[b] <= floor || lane >= SPAN / 4) continue;
        const float4 v = float4(score[b * (SPAN / 4) + lane]);
        UNROLL for (uint i = 0; i < 4; i++) if (v[i] > floor)
            atomic_fetch_add_explicit(bins + uint((most - v[i]) * PER_UNIT), 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint here[EACH], own = 0;
    for (uint i = 0; i < EACH; i++) own += here[i] = atomic_load_explicit(bins + tid * EACH + i, memory_order_relaxed);
    const uint all = simd_sum(own);
    if (lane == 0) before[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint through = simd_prefix_exclusive_sum(own), fit = 0;
    for (uint s = 0; s < sg; s++) through += before[s];
    for (uint i = 0; i < EACH; i++) fit += (through += here[i]) <= KEEP;
    fit = simd_sum(fit);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) before[sg] = fit;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint whole = 0; // bins
    for (uint s = 0; s < GROUPS; s++) whole += before[s];
    floor = most - float(max(whole, 1u)) / float(PER_UNIT);
    for (uint b = sg; b < BLOCKS; b += GROUPS) {
        if (top[b] <= floor || lane >= SPAN / 4) continue;
        const float4 v = float4(score[b * (SPAN / 4) + lane]);
        UNROLL for (uint i = 0; i < 4; i++) {
            if (v[i] <= floor) continue;
            const uint k = atomic_fetch_add_explicit(&size, 1, memory_order_relaxed);
            if (k < KEEP) list[k] = b * SPAN + lane * 4 + i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = min(atomic_load_explicit(&size, memory_order_relaxed), KEEP);
    for (uint k = sg; k < n; k += GROUPS) {
        float sum = 0;
        for (uint i = lane; i < HIDDEN / 4; i += 32)
            sum += dot(float4(W[ulong(list[k]) * (HIDDEN / 4) + i]), float4(X[i]));
        sum = simd_sum(sum);
        if (lane > 0) continue;
        value[k] = sum;
        key[k] = p.temperature > 0 ? cap(sum) / p.temperature + gumbel(p.seed, position[row] + 1, list[k]) : sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= KEEP) return;
    uint rank = tid, ahead = tid;
    if (tid < n) {
        rank = ahead = 0;
        for (uint k = 0; k < n; k++) {
            const bool less = list[k] < list[tid];
            rank += value[k] > value[tid] || (value[k] == value[tid] && less);
            ahead += key[k] > key[tid] || (key[k] == key[tid] && less);
        }
    }
    if (ahead == 0) chosen[row] = list[tid];
    if (rank >= p.count) return;
    token[row * p.count + rank] = tid < n ? list[tid] : ~0u;
    logit[row * p.count + rank] = tid < n ? value[tid] : -INFINITY;
}
