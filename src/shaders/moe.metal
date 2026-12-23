#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// Routed experts: score, route, experts, combine, with a barrier between each.
//
// Pairs (row, rank) are grouped by expert, so that one SIMD group reads a piece of an expert's weights once for up to
// 16 rows that use it. A pair is numbered row * 8 + rank.
//
// Passes of more than 16 rows round inputs and weights to int8, which the unit multiplies twice as fast as half.
//
// All products run on the matrix unit with both operands in registers: 16 rows of x times 32 rows of w, 32 columns at a
// time. Of every 8 rows and 16 columns a lane holds four consecutive columns of one row (`layout` checks this).

constant constexpr uint HIDDEN = 2304, INNER = 1152, EXPERTS = 128, TOP = 8, CHUNK = 16, TILES = HIDDEN / 32;
// Of the router's columns. With few rows there are 18, so that no core has to read much of the gate matrix.
constant uint PARTS [[function_constant(0)]];

struct Item { // rows order[first ..< first + rows] of one expert
    ushort expert, rows;
    uint first;
};
// How the tiles of an item's second matrix learn that its first is done, within one dispatch. `ready` has a bit per
// tile: the last tile of the first matrix sets them all, a tile that has waited too long sets its own.
struct Handover {
    atomic_uint done, ready[3];
};
struct Sizes { // of the dispatches that depend on the routes
    packed_uint3 expert, sum;
};

#define UNROLL _Pragma("clang loop unroll(full)")
// In int8: columns of a row that share a scale, blocks of 16 rows per SIMD group, and SIMD groups that share the
// decoded weights.
constant constexpr uint SEGMENT = 128, BLOCKS = 2, SHARING = 2;

using Product =
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup>;
template <typename T> using Matrix = tensor<device T, dextents<int, 2>, tensor_inline>;
inline uint lane_row(uint lane) {
    return (lane >> 2 & 4) | (lane >> 1 & 3);
}
inline uint lane_quad(uint lane) {
    return (lane & 1) | (lane >> 2 & 2);
}

// Writes 1 if the matrix registers are laid out as assumed here; Metal leaves the layout to the implementation.
template <typename T, typename SUM> bool laid_out(uint lane) {
    Product unit;
    const auto x = unit.template get_left_input_cooperative_tensor<T, T, SUM>();
    const auto w = unit.template get_right_input_cooperative_tensor<T, T, SUM>();
    const auto y = unit.template get_destination_cooperative_tensor<Matrix<T>, Matrix<T>, SUM>();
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
    return simd_all(good);
}
kernel void layout(device uint* ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    const bool all = laid_out<half, float>(lane) && laid_out<int8_t, int>(lane);
    if (lane == 0) *ok = all;
}

// Router logits in FP32 for 16 rows, 32 experts and one part of the columns; `logits` is [chunk][part][row][expert].
kernel void score(device const bfloat4* gate [[buffer(0)]], device const half4* X [[buffer(1)]],
                  device float4* logits [[buffer(2)]], constant uint& rows [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BLOCKS = HIDDEN / 4;
    const uint SPAN = BLOCKS / PARTS;
    const uint block = tg % 4, part = tg / 4 % PARTS, chunk = tg / 4 / PARTS;
    const uint row = lane_row(lane), quad = lane_quad(lane), first = chunk * CHUNK + row;
    if (chunk * CHUNK >= rows) return;
    Product unit;
    auto x = unit.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto w = unit.template get_right_input_cooperative_tensor<half, bfloat, float>();
    auto y = unit.template get_destination_cooperative_tensor<Matrix<half>, Matrix<bfloat>, float>();
    UNROLL for (uint i = 0; i < 16; i++) {
        x[i] = 0;
        y[i] = 0;
    }
    for (uint k = part * SPAN + quad; k < (part + 1) * SPAN; k += 8) {
        UNROLL for (uint h = 0; h < 2; h++) {
            UNROLL for (uint b = 0; b < 2; b++) {
                if (first + b * 8 >= rows) continue;
                const half4 v = X[(first + b * 8) * BLOCKS + k + h * 4];
                UNROLL for (uint i = 0; i < 4; i++) x[h * 8 + b * 4 + i] = v[i];
            }
            UNROLL for (uint t = 0; t < 4; t++) {
                const bfloat4 v = gate[(block * 32 + row + t * 8) * BLOCKS + k + h * 4];
                UNROLL for (uint i = 0; i < 4; i++) w[h * 16 + t * 4 + i] = v[i];
            }
        }
        unit.run(x, w, y);
    }
    UNROLL for (uint i = 0; i < 16; i += 4)
        logits[((chunk * PARTS + part) * CHUNK + row + i % 8 * 2) * (EXPERTS / 4) + block * 8 + quad + i / 8 * 4] =
            float4(y[i], y[i + 1], y[i + 2], y[i + 3]);
}

// Top 8 of sigmoid + bias for one row, by one SIMD group. Lane k returns the expert of rank k and its weight.
struct Choice {
    uint expert;
    float share;
};
inline Choice top8(device const float4* logits, device const packed_float4* bias, uint row, uint lane) {
    float4 sum = 0;
    UNROLL for (uint p = 0; p < PARTS; p++) sum +=
        logits[((row / CHUNK * PARTS + p) * CHUNK + row % CHUNK) * (EXPERTS / 4) + lane];
    const float4 s = 1.0f / (1.0f + exp(-sum));
    float4 key = s + float4(bias[lane]);
    Choice mine = {0, 0};
    float total = 0;
    UNROLL for (uint k = 0; k < TOP; k++) {
        const float best = max(max(key.x, key.y), max(key.z, key.w));
        const bool4 at = key == best;
        const uint i = at.x ? 0 : at.y ? 1 : at.z ? 2 : 3;
        const uint e = min(simd_min(simd_max(best) == best ? lane * 4 + i : ~0u), EXPERTS - 1);
        const float chosen = simd_max(e / 4 == lane ? s[e % 4] : 0.0f);
        if (e / 4 == lane) key[e % 4] = -INFINITY;
        if (k == lane) mine = {e, chosen};
        total += chosen;
    }
    mine.share *= 8.0f / (total + 1e-20f);
    return mine;
}

constant constexpr uint SET = 0x88888888; // a chosen (row, expert) has the four bits 8 | rank
inline uint chosen_rows(uint word) {
    return popcount(word & SET);
}

// Where an expert's pairs and items start, from the counts of all experts; one lane per expert.
inline uint2 starts(uint2 count, uint sg, threadgroup uint2* before) {
    uint2 at = simd_prefix_exclusive_sum(count);
    before[sg] = simd_sum(count);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < sg; i++) at += before[i];
    return at;
}
inline void list_items(uint expert, uint2 count, uint2 at, uint most, device Item* items) {
    for (uint j = 0; j < count.y; j++)
        items[at.y + j] = {ushort(expert), ushort(min(most, count.x - j * most)), at.x + j * most};
}
inline uint list_pairs(uint word, uint first_row, uint at, device ushort* order) { // returns the next free place
    while (word) {
        const uint r = ctz(word & SET) / 4;
        order[at++] = ushort((first_row + r) * TOP + (word >> r * 4 & 7));
        word &= ~(15u << r * 4);
    }
    return at;
}
inline Sizes sizes_for(uint items, uint rows, constant uint2& tiles) {
    return {packed_uint3(items * tiles.x, 1, 1), packed_uint3(rows * tiles.y, 1, 1)};
}

// Chooses and groups up to 16 rows in one threadgroup: a SIMD group per row, then a lane per expert.
kernel void route(device const float4* logits [[buffer(0)]], device const packed_float4* bias [[buffer(1)]],
                  device float* share [[buffer(2)]], device ushort* experts [[buffer(3)]],
                  device ushort* order [[buffer(4)]], device Item* items [[buffer(5)]],
                  device Sizes& sizes [[buffer(6)]], constant uint& rows [[buffer(7)]],
                  constant uint2& tiles [[buffer(8)]], device uint4* handover [[buffer(9)]],
                  threadgroup atomic_uint* bits [[threadgroup(0)]], threadgroup uint2* before [[threadgroup(1)]],
                  uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    if (tid < EXPERTS * 2) atomic_store_explicit(bits + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < rows) {
        const Choice c = top8(logits, bias, sg, lane);
        if (lane < TOP) {
            share[sg * TOP + lane] = c.share;
            experts[sg * TOP + lane] = ushort(c.expert);
            atomic_fetch_or_explicit(bits + c.expert * 2 + sg / 8, (8 | lane) << (sg % 8 * 4), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 word = 0, count = 0;
    if (tid < EXPERTS) {
        word.x = atomic_load_explicit(bits + tid * 2, memory_order_relaxed);
        word.y = atomic_load_explicit(bits + tid * 2 + 1, memory_order_relaxed);
        count.x = chosen_rows(word.x) + chosen_rows(word.y);
        count.y = count.x > 0;
    }
    const uint2 at = starts(count, sg, before);
    if (tid >= EXPERTS) return;
    list_items(tid, count, at, CHUNK, items);
    if (count.y) handover[at.y] = 0;
    if (tid == EXPERTS - 1) sizes = sizes_for(at.y + count.y, rows, tiles);
    list_pairs(word.y, 8, list_pairs(word.x, 0, at.x, order), order);
}

// The same in two steps for more rows: one threadgroup per 16 rows chooses,
kernel void choose(device const float4* logits [[buffer(0)]], device const packed_float4* bias [[buffer(1)]],
                   device float* share [[buffer(2)]], device ushort* experts [[buffer(3)]],
                   device atomic_uint* bits [[buffer(4)]], constant uint& rows [[buffer(5)]],
                   uint chunk [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    device atomic_uint* mine = bits + chunk * EXPERTS * 2;
    if (tid < EXPERTS * 2) atomic_store_explicit(mine + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    const uint row = chunk * CHUNK + sg;
    if (row >= rows) return;
    const Choice c = top8(logits, bias, row, lane);
    if (lane >= TOP) return;
    share[row * TOP + lane] = c.share;
    experts[row * TOP + lane] = ushort(c.expert);
    atomic_fetch_or_explicit(mine + c.expert * 2 + sg / 8, (8 | lane) << (sg % 8 * 4), memory_order_relaxed);
}
// and a single one groups: eight lanes per expert, each with an eighth of the rows.
constant constexpr uint SLICES = 8;
kernel void group(device const uint* bits [[buffer(0)]], device ushort* order [[buffer(1)]],
                  device Item* items [[buffer(2)]], device Sizes& sizes [[buffer(3)]],
                  constant uint& rows [[buffer(4)]], constant uint2& tiles [[buffer(5)]],
                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]], threadgroup uint2* before [[threadgroup(0)]]) {
    const uint words = (rows + 7) / 8, most = SHARING * BLOCKS * CHUNK, expert = tid / SLICES, slice = tid % SLICES;
    const uint first = words * slice / SLICES, end = words * (slice + 1) / SLICES;
    uint mine = 0;
    for (uint w = first; w < end; w++) mine += chosen_rows(bits[(w / 2 * EXPERTS + expert) * 2 + w % 2]);
    // The first lane of an expert speaks for it.
    uint all = mine;
    UNROLL for (uint s = 1; s < SLICES; s *= 2) all += simd_shuffle_xor(all, ushort(s));
    uint2 at = slice ? 0 : uint2(all, (all + most - 1) / most);
    const uint2 count = at;
    at = starts(count, sg, before);
    if (slice == 0) list_items(expert, count, at, most, items);
    if (tid == (EXPERTS - 1) * SLICES) sizes = sizes_for(at.y + count.y, rows, tiles);
    uint to = simd_shuffle(at.x, ushort(lane - slice));
    uint earlier = simd_prefix_exclusive_sum(mine);
    earlier -= simd_shuffle(earlier, ushort(lane - slice));
    to += earlier;
    for (uint w = first; w < end; w++) to = list_pairs(bits[(w / 2 * EXPERTS + expert) * 2 + w % 2], w * 8, to, order);
}

// Weights in the order in which the registers take them: 32 rows and 64 columns, a lane's part of them in each element.
// The layers stored as NVFP4 keep their 4 bits (E2M1) per weight. Those stored as MXFP8 become 5-bit integers from -16
// to 15, plus 16: their low four bits, and the fifth of all 16 columns of part t together.
template <bool FIVE> struct Codes;
template <> struct Codes<false> {
    struct Whole { // with an FP8 (E4M3) scale per 16 columns
        uint4 w[2][32];
        packed_uchar4 s[32];
    };
    struct Tile { // as used: 4 bits per scale, the steps below the largest of its output (see `narrow`)
        uint4 w[2][32];
        ushort s[32];
    };
};
template <> struct Codes<true> {
    struct Whole {
        uint4 w[2][32];
        uint2 b[32];
        packed_uchar4 s[32];
    };
    struct Tile {
        uint4 w[2][32];
        uint2 b[32];
        ushort s[32];
    };
};
inline uint2 fifth(device const Codes<false>::Tile&, uint) {
    return 0;
}
inline uint2 fifth(device const Codes<true>::Tile& tile, uint lane) {
    return tile.b[lane];
}

kernel void pack(device const uint2* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
                 device Codes<false>::Whole* out [[buffer(2)]], constant uint& blocks [[buffer(3)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device auto& tile = out[ulong(tg.y) * (blocks / 4) + tg.x];
    UNROLL for (uint t = 0; t < 4; t++) {
        const ulong j = (ulong(tg.y) * 32 + lane_row(lane) + t * 8) * blocks + tg.x * 4 + lane_quad(lane);
        UNROLL for (uint i = 0; i < 2; i++) tile.w[i][lane][t] = W[j][i];
        tile.s[lane][t] = S[j];
    }
}

// A lane's codes of a tile. `t` counts its outputs and `k` quads of columns.
template <bool FIVE> struct Lane {
    uint4 w[2] = {};
    uint2 b = 0;
    uint4 get(uint t, uint k) const {
        const uint4 low = uint4(w[k / 2][t]) >> (uint4(0, 4, 8, 12) + k % 2 * 16) & 15;
        return FIVE ? low | (uint4(b[k / 2]) >> (uint4(0, 1, 2, 3) + t * 4 + k % 2 * 16) & 1) << 4 : low;
    }
    void put(uint t, uint k, uint4 q) {
        const uint4 low = q & 15, high = q >> 4;
        w[k / 2][t] |= (low.x | low.y << 4 | low.z << 8 | low.w << 12) << (k % 2 * 16);
        if (FIVE) b[k / 2] |= (high.x | high.y << 1 | high.z << 2 | high.w << 3) << (t * 4 + k % 2 * 16);
    }
};

// Weights with four significant bits often lie halfway between two codes. This makes all of them round down, whatever
// the last bit of the quotient; likewise for equally good scales.
constant constexpr float DOWN = 1 - 0x1p-16f;
template <bool FIVE> inline uint4 nearest(float4 v) {
    if (FIVE) return uint4(clamp(rint(v), -16.0f, 15.0f) + 16.0f);
    // The magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
    const float4 a = abs(v);
    const uint4 q =
        select(select(uint4(min(ceil(a * 2.0f - 0.5f), 4.0f)), select(uint4(5), uint4(6), a > 3.5f), a > 2.5f),
               uint4(7), a > 5.0f);
    return q | select(uint4(0), uint4(8), v < 0.0f);
}
template <bool FIVE> inline float4 value(uint4 code) {
    if (FIVE) return float4(code) - 16.0f;
    const uint4 q = code & 7;
    const float4 c = float4(q), a = select(select(c * 0.5f, c - 2.0f, q > 3), c * 2.0f - 8.0f, q > 5);
    return select(a, -a, code > 7);
}

// Four MXFP8 weights:
inline float4 weights(uint codes, float power) {
    const ushort4 c = ushort4(as_type<uchar4>(codes));
    return float4(as_type<half4>((c & 127) << 7 | (c & 128) << 8)) * power;
}
inline float power_of(uchar s) { // what `weights` lacks: 2^8 and the block's scale 2^(s-127)
    return as_type<float>((uint(s) + 8) << 23);
}
// The largest magnitude in each expert's matrix, as the bits of a float; 32 * 64 blocks of 16 weights per SIMD group.
kernel void largest(device const uint4* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
                    device atomic_uint* most [[buffer(2)]], constant uint& groups [[buffer(3)]], // per expert
                    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float peak = 0;
    for (uint i = 0; i < 64; i++) {
        const ulong j = (ulong(tg) * 64 + i) * 32 + lane;
        const float power = power_of(S[j / 2]);
        UNROLL for (uint k = 0; k < 4; k++) {
            const float4 v = abs(weights(W[j][k], power));
            peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }
    peak = simd_max(peak);
    if (lane == 0) atomic_fetch_max_explicit(&most[tg / groups], as_type<uint>(peak), memory_order_relaxed);
}
// MXFP8 to five bits. Of nine block scales around the one that maps the largest weight to 15, takes that with the least
// squared error. Scales stay out of E4M3's subnormals, which `scales` cannot decode; only blocks of nearly zero weights
// would use them.
kernel void requantise(device const uint4* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
                       device Codes<true>::Whole* out [[buffer(2)]], constant uint& blocks [[buffer(3)]],
                       device const float* unscale [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    device auto& tile = out[ulong(tg.y) * (blocks / 4) + tg.x];
    const float unit = unscale[tg.y / (HIDDEN / 32)] / 32;
    Lane<true> packed;
    UNROLL for (uint t = 0; t < 4; t++) {
        const ulong j = (ulong(tg.y) * 32 + lane_row(lane) + t * 8) * blocks + tg.x * 4 + lane_quad(lane);
        const float power = power_of(S[j / 2]) / unit;
        float4 g[4];
        float most = 0, least = INFINITY, scale = 0;
        UNROLL for (uint k = 0; k < 4; k++) {
            g[k] = weights(W[j][k], power);
            const float4 a = abs(g[k]);
            most = max(most, max(max(a.x, a.y), max(a.z, a.w)));
        }
        for (uint i = 0; i < 9; i++) {
            float s = clamp(most / 15 * (1.12f - float(i) * 0.045f), 0x1p-6f, 448.0f);
            const float step = as_type<float>((as_type<uint>(s) & 0x7F800000) - (3 << 23));
            s = min(rint(s / step * DOWN) * step, 448.0f);
            float error = 0;
            UNROLL for (uint k = 0; k < 4; k++) {
                const float4 d = g[k] - s * value<true>(nearest<true>(g[k] / s * DOWN));
                error += dot(d, d);
            }
            if (error >= least * DOWN) continue;
            least = error;
            scale = s;
        }
        UNROLL for (uint k = 0; k < 4; k++) packed.put(t, k, nearest<true>(g[k] / scale * DOWN));
        tile.s[lane][t] = uchar((as_type<uint>(scale) >> 20) - (120 << 3));
    }
    UNROLL for (uint i = 0; i < 2; i++) tile.w[i][lane] = packed.w[i];
    tile.b[lane] = packed.b;
}

inline float scale_value(int code) { // E4M3
    return as_type<float>((uint(code) + (120 << 3)) << 20);
}
// Stores scales in 4 bits. The few (0.6% in NVFP4) that lie more than 15 steps below the largest of their output are
// raised to that, and their weights rounded again.
inline void read(device const Codes<false>::Whole& tile, uint lane, thread Lane<false>& to) {
    UNROLL for (uint i = 0; i < 2; i++) to.w[i] = tile.w[i][lane];
}
inline void read(device const Codes<true>::Whole& tile, uint lane, thread Lane<true>& to) {
    UNROLL for (uint i = 0; i < 2; i++) to.w[i] = tile.w[i][lane];
    to.b = tile.b[lane];
}
inline void write(device Codes<false>::Tile& tile, uint lane, thread const Lane<false>& from) {
    UNROLL for (uint i = 0; i < 2; i++) tile.w[i][lane] = from.w[i];
}
inline void write(device Codes<true>::Tile& tile, uint lane, thread const Lane<true>& from) {
    UNROLL for (uint i = 0; i < 2; i++) tile.w[i][lane] = from.w[i];
    tile.b[lane] = from.b;
}
template <bool FIVE>
kernel void narrow(device const typename Codes<FIVE>::Whole* in [[buffer(0)]],
                   device typename Codes<FIVE>::Tile* out [[buffer(1)]], device uchar4* top [[buffer(2)]],
                   constant uint& tiles [[buffer(3)]], // of an output
                   uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    in += ulong(tg) * tiles;
    out += ulong(tg) * tiles;
    uchar4 most = 0;
    for (uint g = 0; g < tiles; g++) most = max(most, uchar4(in[g].s[lane]));
    most = max(most, simd_shuffle_xor(most, 1)); // the lanes that hold other columns of the same rows
    most = max(most, simd_shuffle_xor(most, 8));
    if (lane_quad(lane) == 0) top[tg * 8 + lane_row(lane)] = most;
    for (uint g = 0; g < tiles; g++) {
        Lane<FIVE> old, now;
        read(in[g], lane, old);
        uint steps = 0;
        UNROLL for (uint t = 0; t < 4; t++) {
            const int before = in[g].s[lane][t], s = max(before, int(most[t]) - 15);
            steps |= uint(int(most[t]) - s) << (t * 4);
            const float ratio = scale_value(before) / scale_value(s) * DOWN;
            UNROLL for (uint k = 0; k < 4; k++) {
                const uint4 q = old.get(t, k);
                now.put(t, k, s == before ? q : nearest<FIVE>(value<FIVE>(q) * ratio));
            }
        }
        write(out[g], lane, now);
        out[g].s[lane] = ushort(steps);
    }
}
template [[host_name("narrow_fp4")]] kernel void narrow<false>(device const Codes<false>::Whole*,
                                                               device Codes<false>::Tile*, device uchar4*,
                                                               constant uint&, uint, uint);
template [[host_name("narrow_int5")]] kernel void
narrow<true>(device const Codes<true>::Whole*, device Codes<true>::Tile*, device uchar4*, constant uint&, uint, uint);

// Two weights at a time, as halves. FP4: the bits go to the sign and to the top of the exponent and mantissa. The
// exponent bias differs by a constant, which leaves 2^-14 of the value; subnormals stay exact.
inline half2 fp4(uint sign, uint rest) {
    return as_type<half2>((sign & 0x80008000) | (rest & 0x0E000E00));
}
// Five bits go to the top of the mantissa of 1, which makes 1.5 + weight / 32.
inline half2 int5(uint low, uint high) {
    return as_type<half2>((low & 0x01E001E0) | (high & 0x02000200) | 0x3C003C00);
}
inline uint shift(uint v, int left) {
    return left < 0 ? v >> -left : v << left;
}
// Eight columns in the order 0 4 1 5 2 6 3 7, times 2^-14 (FP4) or 1/32, of part t of a lane. x is put in the same
// order. Products with a scale are exact.
struct Eight {
    half4 lo, hi;
};
template <bool FIVE> inline Eight decode(uint q, uint high, int t, half scale) {
    if (FIVE) {
        const half4 lo(int5(q << 5, shift(high, 9 - t * 4)), int5(q << 1, shift(high, 8 - t * 4)));
        const half4 hi(int5(q >> 3, shift(high, 7 - t * 4)), int5(q >> 7, shift(high, 6 - t * 4)));
        return {fma(lo, half4(scale), half4(-1.5h * scale)), fma(hi, half4(scale), half4(-1.5h * scale))};
    }
    return {half4(fp4(q << 12, q << 9), fp4(q << 8, q << 5)) * scale,
            half4(fp4(q << 4, q << 1), fp4(q, q >> 3)) * scale};
}
inline Eight arrange(half4 a, half4 b) {
    return {half4(a.x, b.x, a.y, b.y), half4(a.z, b.z, a.w, b.w)};
}
inline half4 scales(ushort steps, ushort4 top) {
    return as_type<half4>(top - (ushort4(steps << 7, steps << 3, steps >> 1, steps >> 5) & 0x780));
}

// Four outputs of a pair.
template <bool OUT, typename To> inline void store(To Y, device const ushort* order, uint pair, uint col, float4 z) {
    if constexpr (OUT)
        Y[order[pair] * (HIDDEN / 4) + col] = half4(z);
    else {
        // Gate and up rows alternate: tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25.
        const float2 g = z.xz, u = z.yw;
        Y[pair * (INNER / 2) + col] = half2(tanh(g * 0.25f) * 4.0f / (1.0f + exp(-g)) * tanh(u * 0.04f) * 25.0f);
    }
}

// Up to 16 rows (an item) times 32 rows of an expert's matrix.
template <bool FIVE, bool OUT, typename From, typename To>
inline void multiply(device const typename Codes<FIVE>::Tile* W, device const float* unscale, Item it,
                     device const ushort* order, From X, To Y, device const uchar4* tops, uint tile, uint lane) {
    constexpr uint COLS = OUT ? INNER : HIDDEN;
    const uint row = lane_row(lane), quad = lane_quad(lane);
    Product unit;
    auto x = unit.template get_left_input_cooperative_tensor<half, half, float>();
    auto w = unit.template get_right_input_cooperative_tensor<half, half, float>();
    auto y = unit.template get_destination_cooperative_tensor<Matrix<half>, Matrix<half>, float>();
    UNROLL for (uint i = 0; i < 16; i++) {
        x[i] = 0;
        y[i] = 0;
    }
    const bool two = it.rows > 8; // otherwise the lower half of x stays zero
    From source[2];
    UNROLL for (uint b = 0; b < 2; b++) {
        const uint r = it.first + min(row + b * 8, it.rows - 1u);
        source[b] = X + (OUT ? r : order[r] / TOP) * (COLS / 4) + quad * 4;
    }
    W += (ulong(it.expert) * TILES + tile) * (COLS / 64);
    // The largest scale of each output, as the bits of a half.
    const ushort4 top = (ushort4(tops[(it.expert * TILES + tile) * 8 + row]) << 7) + (8 << 10);
    for (uint g = 0; g < COLS / 64; g++) {
        uint4 c[2];
        UNROLL for (uint i = 0; i < 2; i++) c[i] = W[g].w[i][lane];
        const uint2 high = fifth(W[g], lane);
        const half4 scale = scales(W[g].s[lane], top);
        UNROLL for (uint h = 0; h < 2; h++) {
            UNROLL for (uint b = 0; b < 2; b++) {
                if (b && !two) continue;
                const Eight v = arrange(source[b][g * 16 + h * 2], source[b][g * 16 + h * 2 + 1]);
                UNROLL for (uint i = 0; i < 4; i++) {
                    x[b * 4 + i] = v.lo[i];
                    x[8 + b * 4 + i] = v.hi[i];
                }
            }
            UNROLL for (uint t = 0; t < 4; t++) {
                const Eight v = decode<FIVE>(c[h][t], high[h], t, scale[t]);
                UNROLL for (uint i = 0; i < 4; i++) {
                    w[t * 4 + i] = v.lo[i];
                    w[16 + t * 4 + i] = v.hi[i];
                }
            }
            unit.run(x, w, y);
        }
    }
    UNROLL for (uint i = 0; i < 16; i += 4) {
        const uint r = row + i % 8 * 2, col = tile * 8 + quad + i / 8 * 4;
        if (r >= it.rows) continue;
        store<OUT>(Y, order, it.first + r, col, float4(y[i], y[i + 1], y[i + 2], y[i + 3]) * unscale[it.expert]);
    }
}

// Makes the stores of other threadgroups visible that came before a change of an atomic which this one has seen, and
// its own to those that see its next change. Both sides need this, and pointers that are coherent across the device.
inline void fence() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

// All items' first matrices, then their second ones, whose tiles start while the last of the first still run: apart, a
// barrier leaves most of the GPU idle until these are done. Threadgroups start in order, so an item's first matrix is
// nearly always done by then. Metal does not promise progress to a threadgroup that another waits for. So the wait has
// a limit, after which a tile leaves its work to the last tile of the first matrix.
constant constexpr uint PATIENCE = 4096;
template <bool FIVE>
kernel void expert_few(device const typename Codes<FIVE>::Tile* up [[buffer(0)]],
                       device const typename Codes<FIVE>::Tile* down [[buffer(1)]],
                       device const float* unscale [[buffer(2)]], device const Item* items [[buffer(3)]],
                       device const ushort* order [[buffer(4)]], device const half4* X [[buffer(5)]],
                       device coherent(device) half4* inner [[buffer(6)]], device half4* Y [[buffer(7)]],
                       device const uchar4* up_tops [[buffer(8)]], device const uchar4* down_tops [[buffer(9)]],
                       device Handover* handover [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
                       uint tgs [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint first = tgs / 2, n = tg % first / TILES, tile = tg % TILES;
    const Item it = items[n];
    device Handover& h = handover[n];
    const auto second = [&](uint k) {
        multiply<FIVE, true>(down, unscale + EXPERTS, it, order, (device const coherent(device) half4*)inner, Y,
                             down_tops, k, lane);
    };
    if (tg < first) {
        multiply<FIVE, false>(up, unscale, it, order, X, (device coherent(device) half2*)inner, up_tops, tile, lane);
        fence();
        simdgroup_barrier(mem_flags::mem_device);
        uint done = 0;
        if (lane == 0) done = atomic_fetch_add_explicit(&h.done, 1, memory_order_relaxed);
        if (simd_broadcast_first(done) != TILES - 1) return;
        fence();
        simdgroup_barrier(mem_flags::mem_device);
        uint left = 0;
        if (lane < 3) left = atomic_exchange_explicit(&h.ready[lane], ~0u, memory_order_relaxed);
        for (uint i = 0; i < 3; i++)
            for (uint word = simd_shuffle(left, ushort(i)); word; word &= word - 1) second(i * 32 + ctz(word));
        return;
    }
    bool ready = false;
    if (lane == 0) {
        const uint bit = 1u << tile % 32;
        for (uint i = 0; i < PATIENCE && !ready; i++)
            ready = atomic_load_explicit(&h.ready[tile / 32], memory_order_relaxed) & bit;
        if (!ready) ready = atomic_fetch_or_explicit(&h.ready[tile / 32], bit, memory_order_relaxed) & bit;
    }
    if (!simd_any(ready)) return;
    fence();
    second(tile);
}
#define FEW(NAME, FIVE)                                                                                                \
    template [[host_name(NAME)]] kernel void expert_few<FIVE>(                                                         \
        device const Codes<FIVE>::Tile*, device const Codes<FIVE>::Tile*, device const float*, device const Item*,     \
        device const ushort*, device const half4*, device coherent(device) half4*, device half4*,                      \
        device const uchar4*, device const uchar4*, device Handover*, uint, uint, uint);
FEW("expert_fp4", false)
FEW("expert_int5", true)

// Rounds rows to int8, with a scale per SEGMENT columns, in the order in which `expert_rounded` takes them.
kernel void round_rows(device const half4* X [[buffer(0)]], device char4* Q [[buffer(1)]],
                       device float* scale [[buffer(2)]], constant uint& columns [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint at = row * (columns / 4) + sg * (SEGMENT / 4) + lane;
    const half4 v = X[at], a = abs(v);
    // A little more than 1/127 of the largest: what lies halfway between two integers goes down, whatever the last bit.
    const float s = simd_max(max(max(a.x, a.y), max(a.z, a.w))) * (1.0001f / 127);
    const char4 mine = char4(rint(float4(v) / max(s, 1e-12f))), other = simd_shuffle_xor(mine, 1);
    Q[at] = lane % 2 ? char4(other.z, mine.z, other.w, mine.w) : char4(mine.x, other.x, mine.y, other.y);
    if (lane == 0) scale[row * (columns / SEGMENT) + sg] = s;
}

// What `expert_rounded` has to know of an output. A weight becomes an integer up to 127 times the output's step.
// It follows from the output's largest scale and the format's largest code, 6 or -16.
inline ushort4 same_ratio(uchar4 top) { // a largest scale with another exponent: only the ratio of the scales counts
    return (ushort4(top & 7) << 7) + (16 << 10);
}
template <bool FIVE> inline half4 to_int8(uchar4 top) { // from `decode` and `scales` to 1/16 of the integer
    return half4((FIVE ? 127 / 8.0f : 1024 * 127 / 6.0f) / float4(as_type<half4>(same_ratio(top))));
}
template <bool FIVE> inline float4 step_of(uchar4 top) { // in the units of `multiply`: 1/32 or 2^-14 of the weight
    return as_type<float4>((uint4(top) + ((FIVE ? 119 : 106) << 3)) << 20) * ((FIVE ? 1 : 6) / 127.0f);
}

// A lane's weights in int8, of 32 rows and 32 columns.
struct Piece {
    uint4 lo, hi;
};
constant constexpr uint PIECES = SEGMENT / 32;

// As `expert`, in int8 and for up to SHARING * BLOCKS * 16 rows. Each SIMD group decodes some pieces of a segment into
// threadgroup memory, and multiplies its rows with all of them. It holds the products of only one block at a time: with
// fewer registers more threadgroups fit on a core.
template <bool FIVE, bool OUT>
kernel void expert_rounded(device const typename Codes<FIVE>::Tile* W [[buffer(0)]],
                           device const float* unscale [[buffer(1)]], device const Item* items [[buffer(2)]],
                           device const ushort* order [[buffer(3)]], device const uint2* X [[buffer(4)]],
                           device half4* Y [[buffer(5)]], device const uchar4* tops [[buffer(6)]],
                           device const float* scale [[buffer(7)]], threadgroup Piece* pieces [[threadgroup(0)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // Many weights of five bits lie halfway between two integers (8 is 63.5): the order of the products decides.
#pragma METAL fp math_mode(safe)
    constexpr uint COLS = OUT ? INNER : HIDDEN;
    const Item it = items[tg / TILES];
    const uint tile = tg % TILES, row = lane_row(lane), quad = lane_quad(lane), first = sg * BLOCKS * CHUNK;
    Product unit;
    auto x = unit.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto w = unit.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    auto y = unit.template get_destination_cooperative_tensor<Matrix<int8_t>, Matrix<int8_t>, int>();
    UNROLL for (uint i = 0; i < 16; i++) y[i] = 0;
    float4 sum[BLOCKS][4] = {};
    uint source[BLOCKS][2];
    UNROLL for (uint i = 0; i < BLOCKS * 2; i++) {
        const uint r = it.first + min(first + row + i * 8, it.rows - 1u);
        source[i / 2][i % 2] = OUT ? r : order[r] / TOP;
    }
    W += (ulong(it.expert) * TILES + tile) * (COLS / 64);
    tops += (it.expert * TILES + tile) * 8; // element i is for outputs i, i + 8, i + 16 and i + 24
    const ushort4 top = same_ratio(tops[row]);
    const half4 factor = to_int8<FIVE>(tops[row]);
    for (uint g = 0; g < COLS / SEGMENT; g++) {
        // In turn, as the other SIMD groups may still read the last segment.
        threadgroup Piece* segment = pieces + g % 2 * PIECES * 32 + lane;
        UNROLL for (uint i = 0; i < PIECES / SHARING; i++) {
            const uint k = sg * (PIECES / SHARING) + i;
            device const auto& codes = W[g * (SEGMENT / 64) + k / 2];
            const uint4 c = codes.w[k % 2][lane];
            const uint high = fifth(codes, lane)[k % 2];
            const half4 f = scales(codes.s[lane], top) * factor;
            Piece piece;
            UNROLL for (uint t = 0; t < 4; t++) {
                const Eight e = decode<FIVE>(c[t], high, t, 1);
                // The weight is 16 times this product. Next to 96, halves are 1/16 apart: the sum rounds it to an
                // integer, which is the low byte.
                piece.lo[t] = as_type<uint>(uchar4(as_type<ushort4>(fma(e.lo, half4(f[t]), half4(96)))));
                piece.hi[t] = as_type<uint>(uchar4(as_type<ushort4>(fma(e.hi, half4(f[t]), half4(96)))));
            }
            segment[k * 32] = piece;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint b = 0; b < BLOCKS; b++) {
            if (first + b * CHUNK >= it.rows) continue;
            UNROLL for (uint k = 0; k < PIECES; k++) {
                const Piece piece = segment[k * 32];
                UNROLL for (uint t = 0; t < 4; t++) {
                    const char4 lo = as_type<char4>(piece.lo[t]), hi = as_type<char4>(piece.hi[t]);
                    UNROLL for (uint i = 0; i < 4; i++) {
                        w[t * 4 + i] = lo[i];
                        w[16 + t * 4 + i] = hi[i];
                    }
                }
                UNROLL for (uint r = 0; r < 2; r++) {
                    const uint2 v = X[source[b][r] * (COLS / 8) + (g * PIECES + k) / 2 * 8 + quad * 2 + k % 2];
                    const char4 lo = as_type<char4>(v.x), hi = as_type<char4>(v.y);
                    UNROLL for (uint i = 0; i < 4; i++) {
                        x[r * 4 + i] = lo[i];
                        x[8 + r * 4 + i] = hi[i];
                    }
                }
                unit.run(x, w, y);
            }
            UNROLL for (uint i = 0; i < 4; i++) {
                const float s = scale[source[b][i % 2] * (COLS / SEGMENT) + g];
                sum[b][i] += s * float4(y[i * 4], y[i * 4 + 1], y[i * 4 + 2], y[i * 4 + 3]);
                UNROLL for (uint j = 0; j < 4; j++) y[i * 4 + j] = 0;
            }
        }
    }
    UNROLL for (uint i = 0; i < BLOCKS * 4; i++) {
        const uint r = first + i / 4 * CHUNK + row + i % 2 * 8, col = quad + i / 2 % 2 * 4;
        if (r >= it.rows) continue;
        float4 step;
        UNROLL for (uint j = 0; j < 4; j++) step[j] = step_of<FIVE>(tops[col % 2 * 4 + j])[col / 2];
        const float4 z = sum[i / 4][i % 4] * step * unscale[it.expert];
        if constexpr (OUT)
            store<OUT>(Y, order, it.first + r, tile * 8 + col, z);
        else
            store<OUT>((device half2*)Y, order, it.first + r, tile * 8 + col, z);
    }
}
#define ROUNDED(NAME, FIVE, OUT)                                                                                       \
    template [[host_name(NAME)]] kernel void expert_rounded<FIVE, OUT>(                                                \
        device const Codes<FIVE>::Tile*, device const float*, device const Item*, device const ushort*,                \
        device const uint2*, device half4*, device const uchar4*, device const float*, threadgroup Piece*, uint, uint, \
        uint);
ROUNDED("up_fp4_rounded", false, false)
ROUNDED("down_fp4_rounded", false, true)
ROUNDED("up_int5_rounded", true, false)
ROUNDED("down_int5_rounded", true, true)

// Weighted sum of each row's eight pairs.
kernel void combine(device const half4* P [[buffer(0)]], device const float* share [[buffer(1)]],
                    device half4* Y [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    const uint row = t / (HIDDEN / 4), col = t % (HIDDEN / 4);
    float4 sum = 0;
    UNROLL for (uint k = 0; k < TOP; k++) sum += share[row * TOP + k] * float4(P[(row * TOP + k) * (HIDDEN / 4) + col]);
    Y[t] = half4(sum);
}
