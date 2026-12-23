// The mixture-of-experts step and the dense products on the real weights: against the definition on the CPU, then their
// speed.
#include "dense.hpp"
#include "moe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
constexpr uint32_t HIDDEN = 2304, INNER = 1152, EXPERTS = 128, TOP = 8, LAYERS = 24, FP4_LAYERS = 20;
constexpr uint32_t FEW = 16; // rows, up to which a row gets the same bits in any pass

double fp8(unsigned c) {
    const unsigned e = c >> 3 & 15, m = c & 7;
    const double v = e ? std::ldexp(1 + m / 8.0, int(e) - 7) : std::ldexp(m / 8.0, -6);
    return c & 128 ? -v : v;
}

constexpr double FP4[] = {0, .5, 1, 1.5, 2, 3, 4, 6};

// The nearest FP4 value; rounds what lies halfway between two values down, whatever its last bit.
constexpr double DOWN = 1 - 0x1p-16;
double nearest(double v) {
    double best = 0;
    for (const double q : FP4)
        if (std::abs(std::abs(v) * DOWN - q) < std::abs(std::abs(v) * DOWN - best)) best = q;
    return std::copysign(best, v);
}

// The nearest integer of five bits.
double nearest5(double v) {
    return std::clamp(std::nearbyint(v * DOWN), -16.0, 15.0);
}

// The block scale for 16 weights in five bits, in units of the matrix's largest weight / 6720: of nine E4M3 values
// around the one that maps the block's largest weight to 15, that with the least squared error. Then rounds the
// weights.
double requantise(double* w) {
    double most = 0, least = INFINITY, scale = 0;
    for (int i = 0; i < 16; i++) most = std::max(most, std::abs(w[i]));
    for (int k = 0; k < 9; k++) {
        double s = std::clamp(most / 15 * (1.12 - k * 0.045), 0x1p-6, 448.0);
        const double step = std::ldexp(1.0, std::ilogb(s) - 3);
        s = std::min(std::nearbyint(s / step * DOWN) * step, 448.0);
        double error = 0;
        for (int i = 0; i < 16; i++) error += std::pow(w[i] - s * nearest5(w[i] / s), 2);
        if (error >= least * DOWN) continue;
        scale = s;
        least = error;
    }
    for (int i = 0; i < 16; i++) w[i] = scale * nearest5(w[i] / scale);
    return scale;
}

// One expert matrix, decoded in double precision straight from the format definitions, and then rounded in the same way
// as on the GPU: MXFP8 to five bits, and all scales to four.
class Matrix {
public:
    Matrix(const Checkpoint& ck, uint32_t layer, bool down) : cols_(down ? INNER : HIDDEN), five_(layer >= FP4_LAYERS) {
        const std::string p =
            "model.llm.layers." + std::to_string(layer) + ".mlp.experts." + (down ? "w2" : "w13") + "_weight";
        w_ = static_cast<const uint8_t*>(ck.data(p));
        s_ = static_cast<const uint8_t*>(ck.data(p + "_scale"));
        if (!five_) {
            amax_ = static_cast<const float*>(ck.data(p + "_amax"));
            denominator_ = *static_cast<const float*>(ck.data(p + "_outer_scale_denominator"));
        }
        for (unsigned i = 0; i < 256; i++) table_[i] = five_ ? fp8(i) : (i & 8 ? -FP4[i & 7] : FP4[i & 7]);
    }
    // `int8`: with weights rounded once more, as for long passes.
    double dot(uint32_t expert, uint32_t row, const double* x, bool int8) {
        const size_t size = size_t(HIDDEN) * cols_, at = expert * size + size_t(row) * cols_;
        std::vector<double> w(cols_);
        for (uint32_t i = 0; i < cols_; i++) w[i] = weight(at + i);
        double unit = five_ ? 1 : double(amax_[expert]) / double(denominator_);
        if (five_) {
            double& most = most_[expert];
            if (most == 0)
                for (size_t i = expert * size; i < (expert + 1) * size; i++) most = std::max(most, std::abs(weight(i)));
            unit = most / 6720;
            for (double& v : w) v /= unit;
        }
        round(w, at);
        if (int8) to_int8(w);
        double sum = 0;
        for (uint32_t i = 0; i < cols_; i++) sum += w[i] * x[i];
        return sum * unit;
    }

    // Squared error of the blocks rounded so far, relative to their squares.
    [[nodiscard]] double loss() const { return lost_ / all_; }

private:
    double weight(size_t i) const {
        if (five_) return table_[w_[i]] * std::ldexp(1.0, s_[i / 32] - 127);
        return table_[w_[i / 2] >> (i % 2 * 4) & 15] * fp8(s_[i / 16]);
    }
    // MXFP8 to five bits, then all to scales that lie at most 15 E4M3 steps below the largest of the output.
    void round(std::vector<double>& w, size_t at) {
        const std::vector<double> before = w;
        scale_.resize(cols_ / 16);
        for (size_t b = 0; b < scale_.size(); b++) scale_[b] = five_ ? requantise(&w[b * 16]) : fp8(s_[at / 16 + b]);
        top_ = 0;
        while (fp8(top_) < *std::max_element(scale_.begin(), scale_.end())) top_++;
        const double least = fp8(top_ - 15);
        for (size_t i = 0; i < w.size(); i++) {
            if (scale_[i / 16] < least) w[i] = least * (five_ ? nearest5(w[i] / least) : nearest(w[i] / least));
            all_ += before[i] * before[i];
            lost_ += std::pow(w[i] - before[i], 2);
        }
        for (double& s : scale_) s = std::max(s, least);
    }
    // To integers up to 127 times a step per output. The factors from codes to integers are halves, as on the GPU.
    void to_int8(std::vector<double>& w) const {
        const double most = (five_ ? 16 : 6) * fp8(top_), decoded = five_ ? 1 / 32.0 : 0x1p-14;
        const float high = 2 * (1 + float(top_ & 7) / 8);
        const auto factor = __fp16((five_ ? 127 / 8.0F : 1024 * 127 / 6.0F) / high);
        for (size_t i = 0; i < w.size(); i++) {
            const double s = scale_[i / 16];
            const auto f = __fp16(float(s / fp8(top_) * double(high)) * float(factor));
            w[i] = std::nearbyint(w[i] / s * decoded * double(f) * 16) * most / 127;
        }
    }
    uint32_t cols_;
    bool five_;
    double most_[EXPERTS] = {}, lost_ = 0, all_ = 0;
    std::vector<double> scale_; // of the blocks of the last output, as E4M3 values, and the largest, as its code
    unsigned top_ = 0;
    const uint8_t *w_, *s_;
    const float* amax_ = nullptr;
    float denominator_ = 1;
    double table_[256];
};

float bf16(uint16_t v) {
    const uint32_t bits = uint32_t(v) << 16;
    float f = 0;
    memcpy(&f, &bits, 4);
    return f;
}

// Rounds inputs to int8, with a scale per 128 columns: the largest value / 127, times `slack`.
void to_int8(std::vector<double>& x, float slack) {
    for (size_t from = 0; from < x.size(); from += 128) {
        const size_t to = std::min(from + 128, x.size());
        float most = 0;
        for (size_t i = from; i < to; i++) most = std::max(most, std::abs(float(__fp16(x[i]))));
        const float s = std::max(most * (slack / 127), 1e-12F);
        for (size_t i = from; i < to; i++) x[i] = double(std::nearbyint(float(__fp16(x[i])) / s) * s);
    }
}
constexpr float SLACK = 1.0001F; // of the experts, which makes ties go down

struct Errors {
    double share = 0, sum = 0; // worst absolute error of a routing weight, worst relative error of a row
    double loss[2] = {};       // worst relative squared error from rounding NVFP4 scales, and MXFP8 to 5 bits
};

// Compares the last visit with the definition: all routes, and every `stride`-th output of a few rows.
void check(const Checkpoint& ck, const Moe& moe, uint32_t layer, uint32_t rows, const __fp16* x, const __fp16* y,
           Errors& worst) {
    const std::string p = "model.llm.layers." + std::to_string(layer) + ".mlp.gate.";
    const auto* gate = static_cast<const uint16_t*>(ck.data(p + "weight"));
    const auto* bias = static_cast<const float*>(ck.data(p + "bias"));
    Matrix in(ck, layer, false), out(ck, layer, true);
    const bool int8 = rows > FEW;
    std::vector<float> g(size_t(EXPERTS) * HIDDEN);
    for (size_t i = 0; i < g.size(); i++) g[i] = bf16(gate[i]);
    for (uint32_t r = 0; r < rows; r++) {
        double score[EXPERTS];
        std::vector<uint32_t> best(EXPERTS);
        std::vector<double> xr(x + size_t(r) * HIDDEN, x + size_t(r + 1) * HIDDEN);
        for (uint32_t e = 0; e < EXPERTS; e++) {
            double s = 0;
            for (uint32_t c = 0; c < HIDDEN; c++) s += double(g[size_t(e) * HIDDEN + c]) * xr[c];
            score[e] = 1 / (1 + std::exp(-s));
            best[e] = e;
        }
        auto key = [&](uint32_t e) { return score[e] + double(bias[e]); };
        std::sort(best.begin(), best.end(), [&](uint32_t a, uint32_t b) { return key(a) > key(b); });
        double sum = 0;
        for (uint32_t k = 0; k < TOP; k++) sum += score[best[k]];
        const uint16_t* chosen = moe.experts() + size_t(r) * TOP;
        if (std::set<uint16_t>(chosen, chosen + TOP).size() != TOP) throw std::runtime_error("not eight experts");
        for (uint32_t k = 0; k < TOP; k++) {
            const uint32_t e = chosen[k];
            // FP32 may order two experts differently only if they are nearly tied.
            if (e >= EXPERTS || key(e) < key(best[TOP - 1]) - 1e-6) throw std::runtime_error("wrong expert chosen");
            worst.share = std::max(worst.share, std::abs(score[e] / sum * 8 - double(moe.shares()[r * TOP + k])));
        }
        if (r != 0 && r != rows / 2 && r != rows - 1) continue;
        std::vector<double> want(HIDDEN), h(INNER);
        const uint32_t stride = 23;
        if (int8) to_int8(xr, SLACK);
        for (uint32_t k = 0; k < TOP; k++) {
            for (uint32_t i = 0; i < INNER; i++) {
                const double a = in.dot(chosen[k], 2 * i, xr.data(), int8),
                             b = in.dot(chosen[k], 2 * i + 1, xr.data(), int8);
                h[i] = std::tanh(a / 4) * 4 / (1 + std::exp(-a)) * std::tanh(b / 25) * 25;
            }
            if (int8) to_int8(h, SLACK);
            for (uint32_t o = 0; o < HIDDEN; o += stride)
                want[o] += score[chosen[k]] / sum * 8 * out.dot(chosen[k], o, h.data(), int8);
        }
        double err = 0, norm = 0;
        for (uint32_t o = 0; o < HIDDEN; o += stride) {
            const double d = want[o] - double(y[size_t(r) * HIDDEN + o]);
            err += d * d;
            norm += want[o] * want[o];
        }
        worst.sum = std::max(worst.sum, std::sqrt(err / norm));
    }
    double& loss = worst.loss[layer >= FP4_LAYERS];
    loss = std::max({loss, in.loss(), out.loss()});
}

template <class F> double gpu_ms(const Gpu& gpu, int repeats, F encode) {
    std::vector<double> t;
    for (int i = 0; i < repeats; i++) {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto* cb = gpu.queue->commandBufferWithUnretainedReferences();
        auto* e = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        encode(e);
        e->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        if (cb->error()) throw std::runtime_error(cb->error()->localizedDescription()->utf8String());
        t.push_back(1e3 * (cb->GPUEndTime() - cb->GPUStartTime()));
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
void experts(Gpu& gpu, const Checkpoint& ck, const std::vector<uint32_t>& sizes) {
    const uint32_t most = *std::max_element(sizes.begin(), sizes.end());
    const Moe moe(gpu, ck, most);
    printf("scratch %.1f MB, copy of the expert weights %.2f GB\n", double(moe.scratch_bytes()) / 1e6,
           double(moe.weight_bytes()) / 1e9);

    // Rows of one text resemble each other and share experts. A common direction gives them the overlap measured on
    // real text, 28 distinct experts for 8 rows.
    const float common = 0.75F;
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<float> base(HIDDEN);
    for (float& v : base) v = normal(rng);
    auto x = NS::TransferPtr(gpu.alloc(size_t(most) * HIDDEN * 2));
    auto y = NS::TransferPtr(gpu.alloc(size_t(most) * HIDDEN * 2));
    auto count = NS::TransferPtr(gpu.alloc(4));
    auto* xf = static_cast<__fp16*>(x->contents());
    for (size_t i = 0; i < size_t(most) * HIDDEN; i++)
        xf[i] = __fp16(common * base[i % HIDDEN] + std::sqrt(1 - common * common) * normal(rng));

    const double weights = HIDDEN * (HIDDEN + INNER) / 1e6; // millions per expert
    for (const uint32_t rows : sizes) {
        Errors errors;
        double distinct[2] = {};
        for (uint32_t l = 0; l < LAYERS; l++) {
            // The row count may come from the GPU: alternate between the two ways to pass it.
            *static_cast<uint32_t*>(count->contents()) = rows;
            memset(y->contents(), 0, y->length());
            gpu_ms(gpu, 1, [&](auto* e) {
                const uint32_t bound = rows > FEW ? most : std::min(most, FEW);
                moe.encode(e, l, l % 2 ? bound : rows, x.get(), 0, y.get(), 0, l % 2 ? count.get() : nullptr);
            });
            const std::set<uint16_t> used(moe.experts(), moe.experts() + size_t(rows) * TOP);
            distinct[l >= FP4_LAYERS] += double(used.size()) / (l >= FP4_LAYERS ? LAYERS - FP4_LAYERS : FP4_LAYERS);
            if (rows == 16 || l % 6 == 0 || l == LAYERS - 1)
                check(ck, moe, l, rows, xf, static_cast<const __fp16*>(y->contents()), errors);
            if (rows > FEW) continue;
            // A row's result must not depend on the rows beside it.
            const auto* yf = static_cast<const __fp16*>(y->contents());
            const std::vector<__fp16> all(yf, yf + size_t(rows) * HIDDEN);
            for (size_t r = 0; r < rows; r++) {
                gpu_ms(gpu, 1, [&](auto* e) { moe.encode(e, l, 1, x.get(), r * HIDDEN * 2, y.get(), 0); });
                if (!std::equal(yf, yf + HIDDEN, all.data() + r * HIDDEN))
                    throw std::runtime_error("a row alone gives another result");
            }
        }
        if (!(errors.sum < 3e-3 && errors.share < 1e-4)) {
            fprintf(stderr, "rows %u: routing weight error %.1e, output error %.1e\n", rows, errors.share, errors.sum);
            throw std::runtime_error("the GPU result is wrong");
        }
        for (const bool wide : {false, true}) {
            const uint32_t from = wide ? FP4_LAYERS : 0, to = wide ? LAYERS : FP4_LAYERS;
            const double ms = gpu_ms(gpu, rows > 64 ? 5 : 15,
                                     [&](auto* e) {
                                         for (uint32_t l = from; l < to; l++) {
                                             moe.encode(e, l, rows, x.get(), 0, y.get(), 0);
                                             e->memoryBarrier(MTL::BarrierScopeBuffers);
                                         }
                                     }) /
                              (to - from);
            const double mb = weights * (wide ? 0.65625 : 0.53125); // with scales
            printf("%3u rows, %5.1f distinct experts, %s: %.4f ms per visit, %3.0f GB/s\n", rows, distinct[wide],
                   wide ? "5 bits" : "NVFP4", ms, distinct[wide] * mb / ms);
        }
        printf("          errors against the CPU: routing weight %.1e, output %.1e\n", errors.share, errors.sum);
        printf("          worst squared error from rounding weights: NVFP4 %.1e, 5 bits %.1e\n", errors.loss[0],
               errors.loss[1]);
        fflush(stdout);
    }
}

// Relative errors of a part of a dense product in a few rows and outputs: of the kernel, against the same rounding to
// int8 on the CPU (of the weights, and in long passes of the inputs), and of the rounding, against BF16.
struct DenseErrors {
    double kernel = 0, rounding = 0;
};
DenseErrors dense_errors(const Checkpoint& ck, const std::string& tensor, uint32_t rows, const __fp16* x,
                         const __fp16* y, size_t width) {
    const auto& shape = ck[tensor].shape;
    const auto* w = static_cast<const uint16_t*>(ck.data(tensor));
    const size_t columns = shape[1];
    const uint32_t some[] = {0, rows / 2, rows - 1};
    std::vector<double> input[3];
    for (int i = 0; i < 3; i++) {
        input[i].assign(x + some[i] * columns, x + (some[i] + 1) * columns);
        if (rows > FEW) to_int8(input[i], 1);
    }
    double kernel = 0, rounding = 0, norm = 0;
    for (size_t o = 0; o < shape[0]; o += std::max(1U, shape[0] / 50)) {
        float most = 0;
        for (size_t c = 0; c < columns; c++) most = std::max(most, std::abs(bf16(w[o * columns + c])));
        const float scale = most / 127;
        for (int i = 0; i < 3; i++) {
            const size_t r = some[i];
            double full = 0, rounded = 0;
            for (size_t c = 0; c < columns; c++) {
                const float v = bf16(w[o * columns + c]);
                full += double(v) * double(x[r * columns + c]);
                if (most > 0) rounded += double(std::rint(v / scale)) * input[i][c];
            }
            rounded *= double(scale);
            const double got = double(y[r * width + o]);
            kernel += (got - rounded) * (got - rounded);
            rounding += (rounded - full) * (rounded - full);
            norm += full * full;
        }
    }
    return {std::sqrt(kernel / norm), std::sqrt(rounding / norm)};
}

void products(Gpu& gpu, const Checkpoint& ck, const std::vector<uint32_t>& sizes) {
    const uint32_t most = *std::max_element(sizes.begin(), sizes.end()), few = std::min(most, FEW);
    std::vector<std::vector<Dense::Part>> parts;
    for (uint32_t l = 0; l < LAYERS; l++) {
        const std::string p = "model.llm.layers." + std::to_string(l) + ".attn.";
        parts.push_back({{p + "wq_du.weight", 0},
                         {p + "gate_attn.weight", 0},
                         {p + "wr_du.weight", 0},
                         {p + "attn_sink_proj.weight", 0},
                         {p + "wk_dv.weight", 1},
                         {p + "wv_dv.weight", 2}});
        if (l % 6 == 5) {
            parts.back().push_back({p + "k_sconv.weight_proj", 1});
            parts.back().push_back({p + "v_sconv.weight_proj", 2});
        }
        parts.push_back({{p + "wo_ud.weight", 0}});
    }
    parts.push_back({{"model.llm.unembed.weight", 0}});
    const uint32_t unembed = LAYERS * 2;
    Dense dense(gpu, ck);
    for (const auto& p : parts) dense.add(p);
    printf("dense weights in int8: %.2f GB\n", double(dense.weight_bytes()) / 1e9);

    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    const size_t input = size_t(most) * 3072, offsets[3] = {0, input * 2, input * 4};
    auto x = NS::TransferPtr(gpu.alloc(input * 6));
    auto y =
        NS::TransferPtr(gpu.alloc(std::max(size_t(most) * dense.width(10), size_t(few) * dense.width(unembed)) * 2));
    auto* xf = static_cast<__fp16*>(x->contents());
    const auto* yf = static_cast<const __fp16*>(y->contents());
    for (size_t i = 0; i < input * 3; i++) xf[i] = __fp16(normal(rng));
    for (const uint32_t rows : sizes) {
        DenseErrors worst;
        std::string lossy;
        for (uint32_t id = 0; id <= unembed; id++) {
            const uint32_t n = id == unembed ? std::min(rows, few) : rows;
            memset(y->contents(), 0, y->length());
            gpu_ms(gpu, 1, [&](auto* e) { dense.encode(e, id, n, x.get(), offsets, y.get(), 0); });
            for (size_t k = 0; k < parts[id].size(); k++) {
                const DenseErrors e = dense_errors(ck, parts[id][k].tensor, n, xf + offsets[parts[id][k].input] / 2,
                                                   yf + dense.offset(id, k), dense.width(id));
                if (!(e.kernel < 3e-3))
                    throw std::runtime_error(parts[id][k].tensor + " is wrong: error " + std::to_string(e.kernel));
                worst.kernel = std::max(worst.kernel, e.kernel);
                if (e.rounding > worst.rounding) lossy = parts[id][k].tensor;
                worst.rounding = std::max(worst.rounding, e.rounding);
            }
            if (n > FEW) continue; // longer passes round the inputs
            const size_t columns = ck[parts[id][0].tensor].shape[1];
            const std::vector<__fp16> all(yf, yf + size_t(n) * dense.width(id));
            for (size_t r = 0; r < n; r++) {
                const size_t skip = r * columns * 2, row[3] = {skip, offsets[1] + skip, offsets[2] + skip};
                gpu_ms(gpu, 1, [&](auto* e) { dense.encode(e, id, 1, x.get(), row, y.get(), 0); });
                if (!std::equal(yf, yf + dense.width(id), all.data() + r * dense.width(id)))
                    throw std::runtime_error("a row alone gives another result");
            }
        }
        double ms[3];
        for (uint32_t k = 0; k < 3; k++) // before attention, after it, unembedding
            ms[k] = gpu_ms(gpu, rows > 64 ? 5 : 15, [&](auto* e) {
                for (uint32_t id = k == 2 ? unembed : k; id <= unembed; id += 2) {
                    if (k < 2 && id == unembed) break;
                    dense.encode(e, id, k == 2 ? std::min(rows, few) : rows, x.get(), offsets, y.get(), 0);
                    e->memoryBarrier(MTL::BarrierScopeBuffers);
                }
            });
        printf("%3u rows: before attention %.4f ms, after it %.4f ms, unembedding (%u rows) %.3f ms\n", rows,
               ms[0] / LAYERS, ms[1] / LAYERS, std::min(rows, few), ms[2]);
        printf("          worst errors: kernel %.1e, rounding to int8 %.1e (%s)\n", worst.kernel, worst.rounding,
               lossy.c_str());
        fflush(stdout);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("usage: micro CHECKPOINT [experts|dense] [ROWS...]");
    const std::string only = argc > 2 && std::isalpha(argv[2][0]) ? argv[2] : "";
    std::vector<uint32_t> sizes;
    for (int i = only.empty() ? 2 : 3; i < argc; i++) sizes.push_back(uint32_t(std::stoul(argv[i])));
    if (sizes.empty()) sizes = {1, 4, 8, 16, 512};
    Gpu gpu;
    const Checkpoint ck(gpu, argv[1]);
    if (only.empty() || only == "experts") experts(gpu, ck, sizes);
    if (only.empty() || only == "dense") products(gpu, ck, sizes);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
