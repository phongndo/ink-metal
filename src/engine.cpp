#include "engine.hpp"
#include "copy.hpp"
#include "core.hpp"
#include "draft.hpp"
#include "head.hpp"
#include "moe.hpp"
#include "tree.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <thread>

namespace {
constexpr uint32_t END = 200006;
constexpr auto HOT = NS::ProcessInfoThermalStateSerious;
constexpr double PATIENCE = 0.02; // seconds to watch for the end of a job before sleeping again
constexpr uint32_t EARLY = 2;     // visits that keep the GPU busy while the CPU encodes the others

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Command buffers that the GPU runs one after the other. Nothing they use may go away before they end.
struct Job {
    std::array<NS::SharedPtr<MTL::CommandBuffer>, 3> parts;
    size_t count = 0; // of the parts, 0 if there is no job
    uint64_t end = 0; // what State::ended counts up to when the last one is done
    Job() = default;
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;
    [[nodiscard]] MTL::CommandBuffer* last() const { return parts[count - 1].get(); }
    ~Job() {
        if (count) last()->waitUntilCompleted();
    }
};

} // namespace

struct Engine::State {
    Gpu gpu;
    Checkpoint weights;
    std::optional<Checkpoint> draft_weights;
    Moe moe;
    Core core;
    Head head;
    std::optional<Drafter> drafter;
    NS::SharedPtr<MTL::Fence> fence;       // between the parts of a job
    NS::SharedPtr<MTL::SharedEvent> ended; // counts the jobs that are done
    uint64_t jobs = 0;
    NS::SharedPtr<MTL::Buffer> token, logit, chosen; // the best tokens after each row, and the one to take
    Draft draft;
    uint32_t ctx;
    std::vector<uint32_t> held; // the committed tokens
    uint32_t pending = 0;       // of them, those the drafter has not read yet; their states lead core.taps()
    CopyIndex copies;           // of the committed tokens, up to date when a tree is grown
    Pace pace;
    double draft_ms = 0, pass_ms = 0; // of the last step on the GPU
    Job drafting, passing;            // last, so that they end before the rest goes away

    State(const std::string& dir, uint32_t context, Draft mode)
        : weights(gpu, dir + "/model-00001-of-00001.safetensors"), moe(gpu, weights, MAX_ROWS),
          core(gpu, weights, context,
               [this](MTL::ComputeCommandEncoder* e, uint32_t layer, uint32_t rows, MTL::Buffer* x, size_t xo,
                      MTL::Buffer* y, size_t yo) { moe.encode(e, layer, rows, x, xo, y, yo); }),
          head(gpu, weights), fence(NS::TransferPtr(gpu.device->newFence())),
          ended(NS::TransferPtr(gpu.device->newSharedEvent())),
          token(NS::TransferPtr(gpu.alloc(size_t(SAVE_ROWS) * Head::KEEP * 4))),
          logit(NS::TransferPtr(gpu.alloc(size_t(SAVE_ROWS) * Head::KEEP * 4))),
          chosen(NS::TransferPtr(gpu.alloc(size_t(SAVE_ROWS) * 4))), draft(mode), ctx(context) {
        if (draft != Draft::NONE) {
            draft_weights.emplace(gpu, dir + "/../draft/model.safetensors");
            drafter.emplace(gpu, *draft_weights, weights, head, context);
            draft_weights->settle(gpu, {"_proj.weight", "_projection.weight", "fc.weight"});
        }
        // By now the large matrices have copies in the kernels' own formats.
        weights.settle(gpu, {"visual.", "mlp.experts.", "attn.w", "gate_attn", "controllers."});
        gpu.hold();
    }

    // Submits what the functions write, one part each. The GPU starts on a part as soon as it is written, while the CPU
    // writes the next one.
    template <class... F> void start(Job& job, F... encode) {
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        const auto submit = [&](auto& write) {
            const bool first = job.count == 0, last = job.count + 1 == sizeof...(F);
            auto cb = NS::RetainPtr(gpu.queue->commandBufferWithUnretainedReferences());
            auto* e = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
            if (!first) e->waitForFence(fence.get());
            write(e);
            if (!last) e->updateFence(fence.get());
            e->endEncoding();
            if (last) cb->encodeSignalEvent(ended.get(), job.end = ++jobs);
            cb->commit();
            job.parts[job.count++] = std::move(cb);
        };
        (submit(encode), ...);
    }

    // Waits until the results of a job can be read. macOS wakes a sleeping thread 90 us after the GPU is done, so sleep
    // only until the last part begins, which should be short, and then watch for its end.
    void watch(const Job& job) {
        if (job.count > 1) job.parts[job.count - 2]->waitUntilCompleted();
        const double from = now();
        while (ended->signaledValue() < job.end && now() - from < PATIENCE) __builtin_arm_yield();
        if (ended->signaledValue() < job.end) job.last()->waitUntilCompleted();
        check(job);
    }

    // Ends a job and returns the GPU's milliseconds.
    double settle(Job& job) {
        if (job.count == 0) return 0;
        job.last()->waitUntilCompleted();
        check(job);
        const double ms = 1e3 * (job.last()->GPUEndTime() - job.parts[0]->GPUStartTime());
        job.count = 0;
        return ms;
    }

    // After an error nothing of the text so far is used again.
    void check(const Job& job) {
        for (size_t i = 0; i < job.count; i++) {
            const auto* error = job.parts[i]->error();
            if (!error) continue;
            held.clear();
            pending = 0;
            throw std::runtime_error(error->localizedDescription()->utf8String());
        }
    }

    // When macOS reports that the machine is too hot, work only half of the time. Call while the GPU has nothing to do.
    static void cool(double ms) {
        if (NS::ProcessInfo::processInfo()->thermalState() >= HOT)
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
    }

    double run(auto... encode) {
        Job job;
        start(job, encode...);
        const double ms = settle(job);
        cool(ms);
        return ms;
    }

    // Drafts what may follow `anchor`, the token after the committed ones.
    void start_draft(uint32_t anchor) {
        if (!drafter) return;
        Drafter& d = *drafter;
        d.pass().anchor = anchor;
        d.pass().position = uint32_t(held.size());
        start(
            drafting, [&](auto* e) { encode_pending(e); }, [&](auto* e) { d.encode_block(e); },
            [&](auto* e) { d.encode_choice(e); });
    }

    static bool truncated(const Sampling& s) { return s.temperature > 0 && (s.top_p < 1 || s.top_k > 0); }

    // Finds the tokens that follow rows first ..< first + rows of the pass.
    void encode_choice(MTL::ComputeCommandEncoder* e, uint32_t first, uint32_t rows, const Sampling& s) const {
        Head::Noise noise;
        if (s.temperature > 0 && !truncated(s))
            noise = {s.temperature, uint32_t(s.seed), core.pass_buffer(), offsetof(Pass, pos) + size_t(first) * 4};
        head.encode(e, rows, core.output(), size_t(first) * HIDDEN * 2, noise,
                    {token.get(), logit.get(), chosen.get()});
    }

    // The token after row `row` of the last choice. Truncated sampling is done here: the candidates hold all but about
    // a thousandth of the probability, and far more tokens than top_p or top_k usually keep.
    uint32_t choice(uint32_t row, uint32_t position, const Sampling& s) const {
        if (!truncated(s)) return static_cast<const uint32_t*>(chosen->contents())[row];
        const auto* t = static_cast<const uint32_t*>(token->contents()) + size_t(row) * Head::KEEP;
        const auto* l = static_cast<const float*>(logit->contents()) + size_t(row) * Head::KEEP;
        uint32_t n = 0;
        float score[Head::KEEP], sum = 0;
        for (; n < Head::KEEP && t[n] < VALID_TOKENS; n++) {
            score[n] = 30 * std::tanh(l[n] / 30) / s.temperature;
            sum += std::exp(score[n] - score[0]);
        }
        float mass = 0, best = -INFINITY;
        uint32_t next = t[0];
        for (uint32_t i = 0; i < n && (i == 0 || (mass < s.top_p * sum && (s.top_k == 0 || i < s.top_k))); i++) {
            const float v = score[i] + gumbel(uint32_t(s.seed), position, t[i]);
            if (v > best) {
                best = v;
                next = t[i];
            }
            mass += std::exp(score[i] - score[0]);
        }
        return next;
    }

    // Keeps the rows of `path` and collects what the drafter needs of them.
    void accept(const std::vector<uint32_t>& path, const Tree& tree) {
        core.commit(path);
        for (const uint32_t row : path) held.push_back(tree.token[row]);
        if (!drafter) return;
        constexpr size_t ROW = size_t(DRAFT_TAPS) * HIDDEN * 2;
        auto* taps = static_cast<uint8_t*>(core.taps()->contents());
        for (size_t i = 0; i < path.size(); i++)
            if (path[i] != i) memcpy(taps + i * ROW, taps + path[i] * ROW, ROW); // path[i] > i, so rows are apart
        pending = uint32_t(path.size());
        drafter->pass().base = uint32_t(held.size()) - pending;
    }
    void encode_pending(MTL::ComputeCommandEncoder* e) {
        if (drafter && pending) drafter->encode_context(e, pending, 0, core.taps());
        pending = 0;
    }

    // Reads tokens held.size() ..< prompt.size() and returns the first new one.
    uint32_t prefill(std::span<const uint32_t> prompt, const Sampling& s) {
        while (true) {
            const uint32_t at = core.length(), n = std::min(uint32_t(prompt.size()) - at, uint32_t(MAX_ROWS));
            const bool end = at + n == prompt.size();
            // The answer only needs the last row and most layers of the drafter only look back over a window: what the
            // last visit computes for the rows before is never read. The other layers do without it as well.
            const size_t far = at + (drafter ? DRAFT_WINDOW : 1) + Core::SETTLE;
            const auto unread = uint32_t(std::min<size_t>(prompt.size() - std::min(far, prompt.size()), n));
            core.chain(prompt.subspan(at, n));
            if (drafter) drafter->pass().base = at;
            run([&](auto* e) { core.encode(e, n, 0, EARLY); },
                [&](auto* e) {
                    core.encode(e, n, EARLY, Core::VISITS, nullptr, unread);
                    e->memoryBarrier(MTL::BarrierScopeBuffers);
                    if (end) encode_choice(e, n - 1, 1, s);
                    if (drafter) drafter->encode_context(e, n, unread, core.taps());
                });
            core.commit(n);
            core.mark();
            held.insert(held.end(), prompt.begin() + at, prompt.begin() + at + n);
            if (end) return choice(0, uint32_t(prompt.size()), s);
        }
    }
};

Engine::Engine(const std::string& model_dir, uint32_t ctx, Draft draft)
    : s_(std::make_unique<State>(model_dir, ctx, draft)) {}
Engine::~Engine() = default;
uint32_t Engine::capacity() const {
    return s_->ctx;
}

Stats Engine::generate(std::span<const uint32_t> prompt, uint32_t max_tokens, const Sampling& sampling,
                       const std::function<bool(std::span<const uint32_t>)>& emit) {
    State& s = *s_;
    if (prompt.empty() || prompt.size() >= s.ctx) throw std::runtime_error("the prompt does not fit the context");
    Stats stats{};
    stats.prompt = uint32_t(prompt.size());
    if (max_tokens == 0) return stats;
    const double start = now();
    s.settle(s.drafting); // if the last answer ended by an exception
    s.settle(s.passing);
    // At least the last prompt token is read again, for its logits.
    uint32_t same = 0;
    while (same < s.held.size() && same + 1 < prompt.size() && s.held[same] == prompt[same]) same++;
    stats.reused = s.core.rewind(same);
    s.held.resize(stats.reused);
    s.copies.cut(stats.reused);
    uint32_t next = s.prefill(prompt, sampling);
    stats.prefill_s = now() - start;
    stats.output = 1;
    const bool more = emit(std::span(&next, 1));
    const double decode = now();
    std::vector<uint32_t> out, path;
    bool go_on = more;
    const auto fits = [&] { return stats.output < max_tokens && s.held.size() + 1 + SAVE_ROWS < s.ctx; };
    double begin = decode;
    while (go_on && fits()) {
        const auto at = uint32_t(s.held.size()); // position of `next`
        Tree tree{{next}, {-1}};
        if (s.drafter) {
            const Drafter& drafter = *s.drafter;
            if (s.drafting.count == 0) s.start_draft(next);
            s.watch(s.drafting);
            s.copies.add(std::span(s.held).subspan(s.copies.size()));
            tree = grow(next, drafter.tokens(), drafter.scores(),
                        {std::min(uint32_t(SAVE_ROWS), max_tokens - stats.output), sampling.temperature,
                         uint32_t(sampling.seed), at, s.draft == Draft::CHAIN || sampling.repeat},
                        s.pace, s.copies);
        }
        const auto rows = uint32_t(tree.token.size());
        s.core.tree(tree.token, tree.parent);
        s.start(
            s.passing, [&](auto* e) { s.core.encode(e, rows, 0, EARLY); },
            [&](auto* e) { s.core.encode(e, rows, EARLY, Core::VISITS); },
            [&](auto* e) { s.encode_choice(e, 0, rows, sampling); });
        s.draft_ms = s.settle(s.drafting);
        s.watch(s.passing);
        // Walk down the tree as long as the target's choice is one of the drafted children.
        out.clear();
        path.assign(1, 0);
        while (true) {
            const uint32_t row = path.back();
            next = s.choice(row, at + uint32_t(path.size()), sampling);
            out.push_back(next);
            if (next == END) break; // so that the next turn can continue from here
            uint32_t child = row + 1;
            while (child < rows && (tree.parent[child] != int32_t(row) || tree.token[child] != next)) child++;
            if (child == rows) break;
            path.push_back(child);
        }
        s.accept(path, tree);
        const double end = now();
        if (s.drafter) s.pace.add(rows, float(1e3 * (end - begin)), uint32_t(out.size()));
        begin = end;
        s.cool(s.draft_ms + s.pass_ms); // as long as the step before took
        stats.output += uint32_t(out.size());
        // The GPU drafts on while the caller gets the tokens.
        if (next != END && fits()) s.start_draft(next);
        s.pass_ms = s.settle(s.passing);
        stats.steps++;
        stats.draft_ms += s.draft_ms;
        stats.pass_ms += s.pass_ms;
        stats.rows += rows;
        go_on = emit(out);
    }
    s.settle(s.drafting);
    stats.decode_s = now() - decode;
    if (s.pending) s.run([&](auto* e) { s.encode_pending(e); });
    s.gpu.hold();
    return stats;
}
