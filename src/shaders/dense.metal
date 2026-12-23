#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// Dense products with int8 weights and one scale per output, on the matrix unit
// with both operands in registers. Decoding multiplies up to 16 rows of half by
// 32 outputs and 32 columns at a time. Prompts round their inputs to int8 as
// well, with a scale for every 128 columns of a row, because the unit
// multiplies int8 by int8 1.7 times faster, 32 rows at a time. Of every 8 rows
// and 16 columns a lane holds four consecutive columns of one row
// (`dense_layout` checks this). Which columns share a register is free as long
// as x and w agree, so a lane takes 16 neighbours of every 64.

#define UNROLL _Pragma("clang loop unroll(full)")

constant uint SPLIT [[function_constant(0)]]; // SIMD groups that share the columns of a tile, at least 2
constant constexpr uint ROWS = 32,
                        TEAM = 4;      // of a prompt: rows per SIMD group, and SIMD groups that use a tile together
constant constexpr uint SEGMENT = 128; // columns of a rounded input that share a scale

struct Tile { // 32 outputs and 64 columns: four columns and four outputs per
              // element
    uint4 w[4][32];
};
// The same in 4 bits, for the drafter: a weight is (code - 8) * step, where the 16 columns of an output that a lane
// holds share a step of 1 to 16.
struct Small {
    ushort4 w[4][32];
    uchar4 step[32];
};
struct DenseP {
    uint columns, rows, width;
    uint x[3];   // where the inputs start, in halves
    uint stride; // from one row of an input to the next, in halves
};

template <int rows>
using Product =
    matmul2d<matmul2d_descriptor(rows, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup>;
template <typename T> using Matrix = tensor<device T, dextents<int, 2>, tensor_inline>;
inline uint lane_row(uint lane) {
    return (lane >> 2 & 4) | (lane >> 1 & 3);
}
inline uint lane_quad(uint lane) {
    return (lane & 1) | (lane >> 2 & 2);
}

// Whether x, w and y are laid out as assumed here; Metal leaves the layout to
// the implementation.
template <int rows, typename X, typename Y> bool laid_out(uint lane) {
    Product<rows> unit;
    const auto x = unit.template get_left_input_cooperative_tensor<X, int8_t, Y>();
    const auto w = unit.template get_right_input_cooperative_tensor<X, int8_t, Y>();
    const auto y = unit.template get_destination_cooperative_tensor<Matrix<X>, Matrix<int8_t>, Y>();
    const uint row = lane_row(lane), col = lane_quad(lane) * 4;
    bool good = x.get_capacity() == rows && w.get_capacity() == 32 && y.get_capacity() == rows;
    for (uint i = 0; i < 32 && good; i++) {
        const auto b = w.get_multidimensional_index(i);
        good &= uint(b[0]) == col + i / 16 * 16 + i % 4 && uint(b[1]) == row + i / 4 % 4 * 8;
        if (i >= rows) continue;
        const auto a = x.get_multidimensional_index(i), c = y.get_multidimensional_index(i);
        const uint2 want(col + i / 8 % 2 * 16 + i % 4, row + i / 4 % 2 * 8 + i / 16 * 16);
        good &= uint(a[0]) == want.x && uint(a[1]) == want.y && uint(c[0]) == want.x && uint(c[1]) == want.y;
    }
    return simd_all(good);
}
kernel void dense_layout(device uint* ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    const bool all = laid_out<16, half, float>(lane) && laid_out<32, int8_t, int>(lane);
    if (lane == 0) *ok = all;
}

// The scale of each output: its largest weight becomes 127.
kernel void dense_scale(device const bfloat4* W [[buffer(0)]], device float* scale [[buffer(1)]],
                        constant uint& columns [[buffer(2)]], uint output [[thread_position_in_grid]]) {
    float most = 0;
    for (uint i = 0; i < columns / 4; i++) {
        const float4 w = abs(float4(W[ulong(output) * (columns / 4) + i]));
        most = max(most, max(max(w.x, w.y), max(w.z, w.w)));
    }
    scale[output] = most / 127;
}
// Rounds the weights to int8 and stores them in the order of the registers;
// outputs beyond the last are 0.
kernel void dense_pack(device const bfloat4* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                       device Tile* out [[buffer(2)]],
                       constant uint2& size [[buffer(3)]], // columns, outputs
                       uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device Tile& tile = out[ulong(at.y) * (size.x / 64) + at.x];
    UNROLL for (uint t = 0; t < 4; t++) {
        const uint o = at.y * 32 + lane_row(lane) + t * 8;
        UNROLL for (uint i = 0; i < 4; i++) {
            char4 q = 0;
            if (o < size.y && scale[o] > 0)
                q = char4(rint(float4(W[ulong(o) * (size.x / 4) + at.x * 16 + lane_quad(lane) * 4 + i]) / scale[o]));
            tile.w[i][lane][t] = as_type<uint>(q);
        }
    }
}

kernel void dense_pack_small(device const bfloat4* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                             device Small* out [[buffer(2)]], constant uint2& size [[buffer(3)]],
                             uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device Small& tile = out[ulong(at.y) * (size.x / 64) + at.x];
    UNROLL for (uint t = 0; t < 4; t++) {
        const uint o = at.y * 32 + lane_row(lane) + t * 8;
        float4 v[4] = {};
        if (o < size.y && scale[o] > 0)
            UNROLL for (uint i = 0; i < 4; i++) v[i] =
                float4(W[ulong(o) * (size.x / 4) + at.x * 16 + lane_quad(lane) * 4 + i]) / scale[o];
        float best = INFINITY, step = 1;
        for (float s = 1; s <= 16; s++) {
            float error = 0;
            UNROLL for (uint i = 0; i < 4; i++) {
                const float4 d = v[i] - s * clamp(rint(v[i] / s), -8.0f, 7.0f);
                error += dot(d, d);
            }
            if (error < best) {
                best = error;
                step = s;
            }
        }
        tile.step[lane][t] = uchar(step);
        UNROLL for (uint i = 0; i < 4; i++) {
            const uint4 code = uint4(clamp(rint(v[i] / step), -8.0f, 7.0f) + 8);
            tile.w[i][lane][t] = ushort(code.x | code.y << 4 | code.z << 8 | code.w << 12);
        }
    }
}

// Columns i * 4 and on of the lane's part of a tile, for its four outputs: int8 weights, four to an element.
inline uint4 weights(device const Tile& tile, uint i, uint lane) {
    return tile.w[i][lane];
}
inline uint4 weights(device const Small& tile, uint i, uint lane) {
    constexpr uint HIGH = 0x80808080;
    const uint4 step = uint4(tile.step[lane]);
    uint4 v = uint4(tile.w[i][lane]);
    v = (v | v << 8) & 0x00FF00FF;
    v = ((v | v << 4) & 0x0F0F0F0F) * step; // a byte per weight: code * step is at most 240
    const uint4 less = step * 0x08080808;
    return ((v | HIGH) - (less & ~HIGH)) ^ ((v ^ ~less) & HIGH); // subtracts byte by byte
}

// Tile `at` of all products in the group, for up to 16 rows.
template <typename T>
kernel void products(device const T* W [[buffer(0)]], device const float4* scale [[buffer(1)]],
                     device const uchar* input [[buffer(2)]], device const half4* X [[buffer(3)]],
                     device half4* Y [[buffer(4)]], constant DenseP& p [[buffer(5)]],
                     threadgroup float4* part [[threadgroup(0)]], uint2 at [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = lane_row(lane), quad = lane_quad(lane), steps = p.columns / 64;
    Product<16> unit;
    auto x = unit.template get_left_input_cooperative_tensor<half, int8_t, float>();
    auto w = unit.template get_right_input_cooperative_tensor<half, int8_t, float>();
    auto y = unit.template get_destination_cooperative_tensor<Matrix<half>, Matrix<int8_t>, float>();
    UNROLL for (uint i = 0; i < 16; i++) y[i] = 0;
    device const half4* source[2]; // rows beyond the last repeat it and are not stored
    UNROLL for (uint b = 0; b < 2; b++) source[b] =
        X + (p.x[input[at.y]] + min(row + b * 8, p.rows - 1) * p.stride) / 4 + quad * 4;
    W += ulong(at.y) * steps;
    for (uint g = sg * steps / SPLIT; g < (sg + 1) * steps / SPLIT; g++) {
        uint4 c[4];
        UNROLL for (uint i = 0; i < 4; i++) c[i] = weights(W[g], i, lane);
        UNROLL for (uint h = 0; h < 2; h++) {
            UNROLL for (uint z = 0; z < 2; z++) {
                UNROLL for (uint t = 0; t < 4; t++) {
                    const char4 v = as_type<char4>(c[h * 2 + z][t]);
                    UNROLL for (uint i = 0; i < 4; i++) w[z * 16 + t * 4 + i] = v[i];
                }
                UNROLL for (uint b = 0; b < 2; b++) {
                    const half4 v = source[b][g * 16 + h * 2 + z];
                    UNROLL for (uint i = 0; i < 4; i++) x[z * 8 + b * 4 + i] = v[i];
                }
            }
            unit.run(x, w, y);
        }
    }
    float4 sum[4];
    UNROLL for (uint i = 0; i < 4; i++) sum[i] = float4(y[i * 4], y[i * 4 + 1], y[i * 4 + 2], y[i * 4 + 3]);
    if (sg > 0) UNROLL for (uint i = 0; i < 4; i++) part[((sg - 1) * 32 + lane) * 4 + i] = sum[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) return;
    for (uint s = 0; s < SPLIT - 1; s++) UNROLL for (uint i = 0; i < 4; i++) sum[i] += part[(s * 32 + lane) * 4 + i];
    UNROLL for (uint i = 0; i < 4; i++) { // four outputs, from i / 2 * 4 on, of a row
        const uint r = row + i % 2 * 8, col = at.y * 8 + quad + i / 2 * 4;
        if (r < p.rows) Y[r * (p.width / 4) + col] = half4(sum[i] * scale[col]);
    }
}

#define PRODUCTS(name, T)                                                                                              \
    template [[host_name(name)]] kernel void products<T>(device const T*, device const float4*, device const uchar*,   \
                                                         device const half4*, device half4*, constant DenseP&,         \
                                                         threadgroup float4*, uint2, uint, uint);
PRODUCTS("products", Tile)
PRODUCTS("products_small", Small)

// Rounds the inputs of a prompt: Q is [input][row][columns], S is
// [input][row][columns / SEGMENT].
kernel void dense_round(device const half4* X [[buffer(0)]], device char4* Q [[buffer(1)]],
                        device float* S [[buffer(2)]], constant DenseP& p [[buffer(3)]],
                        uint3 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint c = at.x * (SEGMENT / 4) + lane, row = at.z * p.rows + at.y;
    const bool inside = c < p.columns / 4; // the last segment may be half as long
    const half4 v = inside ? X[(p.x[at.z] + at.y * p.stride) / 4 + c] : half4(0);
    const half4 a = abs(v);
    const float s = simd_max(max(max(a.x, a.y), max(a.z, a.w))) / 127.0f;
    if (inside) Q[row * (p.columns / 4) + c] = char4(rint(float4(v) / max(s, 1e-12f)));
    if (lane == 0) S[row * ((p.columns + SEGMENT - 1) / SEGMENT) + at.x] = s;
}

// As `products`, for rounded inputs, and rows TEAM * ROWS * at.x and on. Each SIMD group has its own rows: together
// they read a piece of the weights from the cache at about the same time.
kernel void products_rounded(device const Tile* W [[buffer(0)]], device const float4* scale [[buffer(1)]],
                             device const uchar* input [[buffer(2)]], device const uint* Q [[buffer(3)]],
                             device half4* Y [[buffer(4)]], constant DenseP& p [[buffer(5)]],
                             device const float* S [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint quad = lane_quad(lane), steps = p.columns / 64, first = (at.x * TEAM + sg) * ROWS;
    const uint segments = (p.columns + SEGMENT - 1) / SEGMENT;
    if (first >= p.rows) return;
    Product<32> unit;
    auto x = unit.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto w = unit.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    auto y = unit.template get_destination_cooperative_tensor<Matrix<int8_t>, Matrix<int8_t>, int>();
    UNROLL for (uint i = 0; i < 32; i++) y[i] = 0;
    float4 sum[8] = {};
    uint source[4]; // rows beyond the last repeat it and are not stored
    UNROLL for (uint b = 0; b < 4; b++) source[b] =
        input[at.y] * p.rows + min(first + lane_row(lane) + b * 8, p.rows - 1);
    W += ulong(at.y) * steps;
    for (uint g = 0; g < steps; g++) {
        UNROLL for (uint h = 0; h < 2; h++) {
            const uint4 c[2] = {W[g].w[h * 2][lane], W[g].w[h * 2 + 1][lane]};
            UNROLL for (uint z = 0; z < 2; z++) UNROLL for (uint t = 0; t < 4; t++) {
                const char4 v = as_type<char4>(c[z][t]);
                const char4 u = as_type<char4>(Q[source[t] * (p.columns / 4) + quad * 4 + g * 16 + h * 2 + z]);
                UNROLL for (uint i = 0; i < 4; i++) {
                    w[z * 16 + t * 4 + i] = v[i];
                    x[t / 2 * 16 + z * 8 + t % 2 * 4 + i] = u[i];
                }
            }
            unit.run(x, w, y);
        }
        if (g % (SEGMENT / 64) != SEGMENT / 64 - 1 && g + 1 < steps) continue;
        UNROLL for (uint i = 0; i < 8; i++) {
            const float s = S[source[i / 4 * 2 + i % 2] * segments + g / (SEGMENT / 64)];
            sum[i] += s * float4(y[i * 4], y[i * 4 + 1], y[i * 4 + 2], y[i * 4 + 3]);
            UNROLL for (uint k = 0; k < 4; k++) y[i * 4 + k] = 0;
        }
    }
    UNROLL for (uint i = 0; i < 8; i++) {
        const uint r = first + lane_row(lane) + i % 2 * 8 + i / 4 * 16, col = at.y * 8 + quad + i / 2 % 2 * 4;
        if (r < p.rows) Y[r * (p.width / 4) + col] = half4(sum[i] * scale[col]);
    }
}
