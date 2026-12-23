#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;
#include "types.h"

// Attention: softmax(q.k / sqrt(128) + r.rel[distance], sink) times the values and a gate, on the matrix unit.
//
// Each SIMD group takes 16 rows of one head through both products by itself, 32 keys at a time: their scores, the
// softmax, then the sums over their values. All of it stays in registers, so nothing waits for another SIMD group.
// Those of a threadgroup read the same keys at about the same time, that is mostly from the cache.
//
// The unit multiplies half by half four times as fast as float by half, so probabilities are in half, relative to the
// largest one of their query so far. Queries and keys have bounded norms: exp(score - SHIFT) stays in range.

#define UNROLL _Pragma("clang loop unroll(full)")
constant bool TREE [[function_constant(1)]];   // rows are branches of a tree, so positions need not follow the index
constant bool JOINED [[function_constant(0)]]; // one threadgroup sees all keys, so it can finish its heads itself

constant constexpr float NONE = -1e4f, HIDDEN_KEY = -2e4f;          // less than any score, and less than that
constant constexpr float SHIFT = 20.0f, ROOT = 11.313708498984761f; // sqrt(128)
// The norms bound the biases by 16, or 24 a million tokens in; fixed point is finer than half there.
constant constexpr float FIXED = 1024.0f;
constant constexpr uint KEYS = 32, SPAN = 4 * KEYS, BLOCK_ROWS = 16, SHARE = HEADS / KV_HEADS;
constant constexpr uint DIM4 = HEAD_DIM / 4, REL4 = REL_DIM / 4;

template <int K, bool TRANSPOSED>
using Product =
    matmul2d<matmul2d_descriptor(16, 32, K, false, TRANSPOSED, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup>;
template <typename T> using Matrix = tensor<device T, dextents<int, 2>, tensor_inline>;
inline uint lane_row(uint lane) {
    return (lane >> 2 & 4) | (lane >> 1 & 3);
}
inline uint lane_quad(uint lane) {
    return (lane & 1) | (lane >> 2 & 2);
}

// Writes 1 if the matrix registers are laid out as assumed here; Metal leaves the layout to the implementation.
kernel void attend_layout(device uint* ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    Product<32, true> score;
    Product<32, false> blend;
    Product<16, true> bias;
    const auto x = score.template get_left_input_cooperative_tensor<half, half, float>();
    const auto w = score.template get_right_input_cooperative_tensor<half, half, float>();
    const auto s = score.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
    const auto u = blend.template get_left_input_cooperative_tensor<half, half, float>();
    const auto v = blend.template get_right_input_cooperative_tensor<half, half, float>();
    const auto y = blend.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
    const auto rx = bias.template get_left_input_cooperative_tensor<half, half, float>();
    const auto rw = bias.template get_right_input_cooperative_tensor<half, half, float>();
    const auto ry = bias.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
    const uint row = lane_row(lane), quad = lane_quad(lane);
    bool good = x.get_capacity() == 16 && w.get_capacity() == 32 && s.get_capacity() == 16 && u.get_capacity() == 16 &&
                v.get_capacity() == 32 && y.get_capacity() == 16 && rx.get_capacity() == 8 && rw.get_capacity() == 16 &&
                ry.get_capacity() == 16;
#define PLACED(t, i, column, line)                                                                                     \
    (uint(t.get_multidimensional_index(i)[0]) == (column) && uint(t.get_multidimensional_index(i)[1]) == (line))
    for (uint i = 0; i < 32 && good; i++) {
        const uint four = quad * 4 + i % 4, line = row + i / 4 * 8;
        good &= PLACED(w, i, four + i / 16 * 16, row + i / 4 % 4 * 8) &&
                PLACED(v, i, four + i / 8 % 2 * 16, row + i / 4 % 2 * 8 + i / 16 * 16);
        if (i < 16) {
            const uint column = four + i / 8 * 16, high = row + i / 4 % 2 * 8;
            good &= PLACED(x, i, column, high) && PLACED(s, i, column, high) && PLACED(ry, i, column, high);
            good &= PLACED(u, i, column, high) && PLACED(y, i, column, high) && PLACED(rw, i, four, line);
        }
        if (i < 8) good &= PLACED(rx, i, four, line);
    }
    const bool all = simd_all(good);
    if (lane == 0) *ok = all;
}

// Sums over the four lanes that hold the keys of one query, and their largest value.
inline float over_keys(float v) {
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}
// Four values from the eight of a and b, from `at` (0 to 4) on.
inline short4 joined(short4 a, short4 b, uint at) {
    return at == 0 ? a : at == 1 ? short4(a.yzw, b.x) : at == 2 ? short4(a.zw, b.xy) : at == 3 ? short4(a.w, b.xyz) : b;
}
inline float top_key(float v) {
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}

// Keys and distances are not in order in the registers: line i holds number place(i) of 32, so that a lane, which has
// columns quad * 4 + (0 to 3) of every 16, gets numbers quad + 4 * (0 to 7).
inline uint place(uint i) {
    return i / 4 % 4 + i % 4 * 4 + i / 16 * 16;
}

kernel void attend(device const half4* Q [[buffer(0)]], device const half4* R [[buffer(1)]],
                   device const half4* K [[buffer(2)]], device const half4* V [[buffer(3)]],
                   device const half4* rel [[buffer(4)]], device float4* part [[buffer(5)]],
                   device float* mass [[buffer(6)]], constant Pass& pass [[buffer(7)]], constant AttnP& p [[buffer(8)]],
                   device const half4* P [[buffer(9)]], device half4* O [[buffer(10)]],
                   threadgroup short* tables [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (tg.x * (groups / SHARE) + sg / SHARE) * BLOCK_ROWS, head = tg.y * SHARE + sg % SHARE;
    if (first >= pass.rows) return;
    const uint rows = min(BLOCK_ROWS, pass.rows - first), lrow = lane_row(lane), quad = lane_quad(lane);
    // A lane has rows lrow and lrow + 8.
    uint row[2], pos[2];
    UNROLL for (uint b = 0; b < 2; b++) {
        row[b] = first + min(lrow + b * 8, rows - 1);
        pos[b] = pass.pos[row[b]];
    }
    uint newest = 0, oldest = ~0u;
    for (uint i = 0; i < rows; i++) {
        newest = max(newest, pass.pos[first + i]);
        oldest = min(oldest, pass.pos[first + i]);
    }
    const uint start = p.window && oldest + 1 > p.window ? (oldest + 1 - p.window) / SPAN : 0; // in spans
    const uint end = pass.base + (TREE ? pass.rows : first + rows);
    // Keys below `open` are visible to all rows, if near enough.
    const uint open = TREE ? pass.base : pass.base + first + 1;

    Product<32, true> score;
    Product<32, false> blend;
    Product<16, true> bias;
    using Sum = decltype(blend.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>());
    Sum y0, y1, y2, y3; // a quarter of the channels each
#define QUARTERS(DO) DO(0) DO(1) DO(2) DO(3)
#define CLEAR(c) UNROLL for (uint i = 0; i < 16; i++) y##c[i] = 0;
    QUARTERS(CLEAR)
    auto rx = bias.template get_left_input_cooperative_tensor<half, half, float>();
    UNROLL for (uint b = 0; b < 2; b++) {
        const half4 e = R[(row[b] * HEADS + head) * REL4 + quad];
        UNROLL for (uint j = 0; j < 4; j++) rx[b * 4 + j] = e[j];
    }
    // Per query: the sum of the probabilities, and the largest score so far, to which they and the result are relative.
    float total[2] = {0, 0}, peak[2] = {NONE, NONE};
    // Biases of 64 consecutive distances: a lane has numbers quad + 4 * (0 to 15).
    short4 near[2][4];
    uint after = ~0u; // the keys for which the first half of them is there already
    threadgroup short* table = tables + sg * 1024;

    // Which threadgroup sums a span depends on the span alone, so a row's result rounds the same way in any pass.
    for (uint t = (start + (tg.z + p.splits - start % p.splits) % p.splits) * SPAN; t < end; t += p.splits * SPAN)
        for (uint key0 = t; key0 < min(t + SPAN, end); key0 += KEYS) {
            const bool plain = key0 + KEYS <= open && (!p.window || newest - key0 < p.window);
            const bool biased = oldest < key0 + KEYS + REL_EXTENT;
            const uint far = newest - key0 + (TREE ? 16 : 0); // the first of the distances
            auto s = score.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
            if (biased) {
                auto rw = bias.template get_right_input_cooperative_tensor<half, half, float>();
                UNROLL for (uint b = 0; b < 2; b++) {
                    near[b][0] = near[b][2];
                    near[b][1] = near[b][3];
                }
                for (uint h = !TREE && key0 == after; h < 2; h++) {
                    UNROLL for (uint n = 0; n < 4; n++) {
                        const uint d = far - (h * 32 + place(lrow + n * 8));
                        const half4 e = d < REL_EXTENT ? rel[d * REL4 + quad] : half4(0);
                        UNROLL for (uint j = 0; j < 4; j++) rw[n * 4 + j] = e[j];
                    }
                    auto ry = bias.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
                    UNROLL for (uint i = 0; i < 16; i++) ry[i] = 0;
                    bias.run(rx, rw, ry);
                    UNROLL for (uint i = 0; i < 4; i++) {
                        const short4 e =
                            short4(rint(float4(ry[i * 4], ry[i * 4 + 1], ry[i * 4 + 2], ry[i * 4 + 3]) * FIXED));
                        if (!TREE)
                            near[i % 2][h * 2 + i / 2] = e;
                        else
                            UNROLL for (uint j = 0; j < 4; j++)
                                table[(lrow + i % 2 * 8) * 64 + h * 32 + quad + (i / 2 * 4 + j) * 4] = e[j];
                    }
                }
                after = key0 + KEYS;
                if (TREE) simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (TREE) UNROLL for (uint i = 0; i < 16; i++) {
                    const uint b = i / 4 % 2, n = quad + (i / 8 * 4 + i % 4) * 4, key = key0 + n;
                    const bool fresh = key >= pass.base && key < end;
                    const uint column = 16 + n + newest - pos[b] - (fresh ? key - pass.pos[key - pass.base] : 0);
                    s[i] = biased ? float(table[(lrow + b * 8) * 64 + column]) * (ROOT / FIXED) : 0.0f;
                }
            else
                UNROLL for (uint b = 0; b < 2; b++) {
                    // Key k of this query needs bias number k + shift. All of a lane's are in one other lane, which
                    // picks them.
                    const uint shift = newest - pos[b], at = ((quad - shift) % 4 + shift) / 4;
                    const ushort source = ushort((lane & 22) | ((quad + shift) & 1) | ((quad + shift) & 2) << 2);
                    short4 e[2] = {0, 0};
                    if (biased)
                        UNROLL for (uint h = 0; h < 2; h++) e[h] =
                            simd_shuffle(joined(near[b][h], near[b][h + 1], at), source);
                    UNROLL for (uint i = 0; i < 8; i++) s[i / 4 * 8 + b * 4 + i % 4] = e[i / 4][i % 4] * (ROOT / FIXED);
                }

            const ulong line = (ulong(tg.y) * p.cap + (p.window ? key0 % p.cap : key0)) * DIM4 + quad;
#define SCORE(c)                                                                                                       \
    {                                                                                                                  \
        auto x = score.template get_left_input_cooperative_tensor<half, half, float>();                                \
        auto w = score.template get_right_input_cooperative_tensor<half, half, float>();                               \
        UNROLL for (uint i = 0; i < 4; i++) {                                                                          \
            const half4 e = Q[(row[i % 2] * HEADS + head) * DIM4 + c * 8 + i / 2 * 4 + quad];                          \
            UNROLL for (uint j = 0; j < 4; j++) x[i * 4 + j] = e[j];                                                   \
        }                                                                                                              \
        UNROLL for (uint i = 0; i < 8; i++) {                                                                          \
            const half4 e = K[line + place(lrow + i % 4 * 8) * DIM4 + c * 8 + i / 4 * 4];                              \
            UNROLL for (uint j = 0; j < 4; j++) w[i * 4 + j] = e[j];                                                   \
        }                                                                                                              \
        score.run(x, w, s);                                                                                            \
    }
            QUARTERS(SCORE)

            float top[2] = {NONE, NONE};
            UNROLL for (uint i = 0; i < 16; i++) {
                const uint b = i / 4 % 2, key = key0 + quad + (i / 8 * 4 + i % 4) * 4;
                bool seen = true;
                if (!plain) {
                    const bool fresh = TREE && key >= pass.base && key < end;
                    const uint key_pos = fresh ? pass.pos[key - pass.base] : key;
                    seen = key < end && key_pos <= pos[b] && (!p.window || pos[b] - key_pos < p.window) &&
                           (!fresh || (pass.sees[row[b]] >> (key - pass.base) & 1));
                }
                s[i] = seen ? s[i] / ROOT : HIDDEN_KEY;
                top[b] = max(top[b], s[i]);
            }
            UNROLL for (uint b = 0; b < 2; b++) top[b] = max(peak[b], top_key(top[b]));
            if (simd_any(top[0] > peak[0] || top[1] > peak[1])) {
                const float less[2] = {top[0] > peak[0] ? exp(peak[0] - top[0]) : 1.0f,
                                       top[1] > peak[1] ? exp(peak[1] - top[1]) : 1.0f};
#define RESCALE(c) UNROLL for (uint i = 0; i < 16; i++) y##c[i] = y##c[i] * less[i / 4 % 2];
                QUARTERS(RESCALE)
                UNROLL for (uint b = 0; b < 2; b++) {
                    total[b] *= less[b];
                    peak[b] = top[b];
                }
            }
            auto u = blend.template get_left_input_cooperative_tensor<half, half, float>();
            UNROLL for (uint i = 0; i < 4; i++) {
                const float4 e = exp(float4(s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]) - peak[i % 2]);
                total[i % 2] += e.x + e.y + e.z + e.w;
                UNROLL for (uint j = 0; j < 4; j++) u[i * 4 + j] = half(e[j]);
            }
#define BLEND(c)                                                                                                       \
    {                                                                                                                  \
        auto v = blend.template get_right_input_cooperative_tensor<half, half, float>();                               \
        UNROLL for (uint i = 0; i < 8; i++) {                                                                          \
            const half4 e = V[line + place(lrow + (i / 4 * 2 + i % 2) * 8) * DIM4 + c * 8 + i / 2 % 2 * 4];            \
            UNROLL for (uint j = 0; j < 4; j++) v[i * 4 + j] = e[j];                                                   \
        }                                                                                                              \
        blend.run(u, v, y##c);                                                                                         \
    }
            QUARTERS(BLEND)
        }

    UNROLL for (uint b = 0; b < 2; b++) {
        const float unit = exp(peak[b] - SHIFT);
        float all = over_keys(total[b]) * unit;
        if (lrow + b * 8 >= rows) continue;
        const uint q = row[b] * HEADS + head;
        device const half4* mine = P + row[b] * (p.width / 4);
        if (JOINED)
            all += exp(float(((device const half*)mine)[P_SINK + head]) - SHIFT);
        else if (quad == 0)
            mass[q * p.splits + tg.z] = all;
#define FINISH(k)                                                                                                      \
    UNROLL for (uint h = 0; h < 2; h++) {                                                                              \
        const uint c = k * 8 + h * 4 + quad, i = h * 8 + b * 4;                                                        \
        const float4 e = float4(y##k[i], y##k[i + 1], y##k[i + 2], y##k[i + 3]) * unit;                                \
        if (JOINED)                                                                                                    \
            O[q * DIM4 + c] = half4(e / all / (1.0f + exp(-float4(mine[P_GATE / 4 + head * DIM4 + c]))));              \
        else                                                                                                           \
            part[(q * p.splits + tg.z) * DIM4 + c] = e;                                                                \
    }
        QUARTERS(FINISH)
    }
}

// The same for the drafter: 32 queries share a head of keys, 4 heads of 8 rows, and all of them see the keys lo ..<
// end.
kernel void attend_block(device const half4* Q [[buffer(0)]], device const half4* K [[buffer(1)]],
                         device const half4* V [[buffer(2)]], device float4* part [[buffer(3)]],
                         device float* mass [[buffer(4)]], constant DraftPass& p [[buffer(5)]],
                         constant uint& splits [[buffer(6)]], constant uint& layer [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SAME = DRAFT_HEADS / KV_HEADS;
    constant DraftLayer& l = p.layer[layer];
    const uint lrow = lane_row(lane), quad = lane_quad(lane);
    const uint lo = p.position >= l.window ? p.position - l.window + 1 : 0, end = p.position + DRAFT_BLOCK;
    uint query[2]; // a lane has queries lrow and lrow + 8
    UNROLL for (uint b = 0; b < 2; b++) {
        const uint a = sg * BLOCK_ROWS + b * 8 + lrow;
        query[b] = a / SAME * DRAFT_HEADS + tg.x * SAME + a % SAME;
    }
    Product<32, true> score;
    Product<32, false> blend;
    using Sum = decltype(blend.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>());
    Sum y0, y1, y2, y3;
    QUARTERS(CLEAR)
    float total[2] = {0, 0}, peak[2] = {NONE, NONE};
    for (uint t = (lo / SPAN + tg.y) * SPAN; t < end; t += splits * SPAN)
        for (uint key0 = t; key0 < min(t + SPAN, end); key0 += KEYS) {
            const ulong line = (ulong(l.start) + tg.x * l.cap + key0 % l.cap) * DIM4 + quad;
            auto s = score.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
            UNROLL for (uint i = 0; i < 16; i++) s[i] = 0;
#define ASK(c)                                                                                                         \
    {                                                                                                                  \
        auto x = score.template get_left_input_cooperative_tensor<half, half, float>();                                \
        auto w = score.template get_right_input_cooperative_tensor<half, half, float>();                               \
        UNROLL for (uint i = 0; i < 4; i++) {                                                                          \
            const half4 e = Q[query[i % 2] * DIM4 + c * 8 + i / 2 * 4 + quad];                                         \
            UNROLL for (uint j = 0; j < 4; j++) x[i * 4 + j] = e[j];                                                   \
        }                                                                                                              \
        UNROLL for (uint i = 0; i < 8; i++) {                                                                          \
            const half4 e = K[line + place(lrow + i % 4 * 8) * DIM4 + c * 8 + i / 4 * 4];                              \
            UNROLL for (uint j = 0; j < 4; j++) w[i * 4 + j] = e[j];                                                   \
        }                                                                                                              \
        score.run(x, w, s);                                                                                            \
    }
            QUARTERS(ASK)
            float top[2] = {NONE, NONE};
            UNROLL for (uint i = 0; i < 16; i++) {
                const uint b = i / 4 % 2, key = key0 + quad + (i / 8 * 4 + i % 4) * 4;
                s[i] = key >= lo && key < end ? s[i] / ROOT : HIDDEN_KEY;
                top[b] = max(top[b], s[i]);
            }
            UNROLL for (uint b = 0; b < 2; b++) top[b] = max(peak[b], top_key(top[b]));
            if (simd_any(top[0] > peak[0] || top[1] > peak[1])) {
                const float less[2] = {top[0] > peak[0] ? exp(peak[0] - top[0]) : 1.0f,
                                       top[1] > peak[1] ? exp(peak[1] - top[1]) : 1.0f};
                QUARTERS(RESCALE)
                UNROLL for (uint b = 0; b < 2; b++) {
                    total[b] *= less[b];
                    peak[b] = top[b];
                }
            }
            auto u = blend.template get_left_input_cooperative_tensor<half, half, float>();
            UNROLL for (uint i = 0; i < 4; i++) {
                const float4 e = exp(float4(s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]) - peak[i % 2]);
                total[i % 2] += e.x + e.y + e.z + e.w;
                UNROLL for (uint j = 0; j < 4; j++) u[i * 4 + j] = half(e[j]);
            }
            QUARTERS(BLEND)
        }
    UNROLL for (uint b = 0; b < 2; b++) {
        const float unit = exp(peak[b] - SHIFT), all = over_keys(total[b]) * unit;
        const uint to = query[b] * splits + tg.y;
        if (quad == 0) mass[to] = all;
#define KEEP(k)                                                                                                        \
    UNROLL for (uint h = 0; h < 2; h++) {                                                                              \
        const uint i = h * 8 + b * 4;                                                                                  \
        part[to * DIM4 + k * 8 + h * 4 + quad] = float4(y##k[i], y##k[i + 1], y##k[i + 2], y##k[i + 3]) * unit;        \
    }
        QUARTERS(KEEP)
    }
}

// Adds up the splits of a head and applies its sink and gate.
kernel void gate_heads(device const float4* part [[buffer(5)]], device const float* mass [[buffer(6)]],
                       constant AttnP& p [[buffer(8)]], device const half4* P [[buffer(9)]],
                       device half4* O [[buffer(10)]], uint2 at [[thread_position_in_grid]]) {
    const uint q = at.y, c = at.x, head = q % HEADS;
    device const half4* mine = P + q / HEADS * (p.width / 4);
    float4 v = 0;
    float sum = exp(float(((device const half*)mine)[P_SINK + head]) - SHIFT);
    for (uint s = 0; s < p.splits; s++) {
        v += part[(q * p.splits + s) * DIM4 + c];
        sum += mass[q * p.splits + s];
    }
    O[q * DIM4 + c] = half4(v / sum / (1.0f + exp(-float4(mine[P_GATE / 4 + head * DIM4 + c]))));
}
