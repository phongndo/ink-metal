#include "server.hpp"
#include "session.hpp"
#include <algorithm>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <random>
#include <unistd.h>

namespace {
constexpr const char* USAGE = R"(ink - Inkling 2 Mini on Metal

  ink                  chat
  ink run "prompt"     answer once; "-" reads the prompt from standard input
  ink serve            OpenAI-compatible server

  --model DIR          checkpoint folder (default ~/.cache/ink-metal/target)
  --ctx N              tokens of context (default 32768)
  --effort E           none, minimal, low, medium, high, xhigh, max, or 0 to 0.99 (default high)
  --temp T             sampling temperature (default 1; 0 always takes the likeliest token)
  --top-p P --top-k K  sample only from the likeliest tokens (default 1 and 0, which mean all)
  --seed S             repeat the same answer (default random)
  --max-tokens N       stop an answer after N tokens
  --draft MODE         tree (fastest), chain (repeats plain decoding bit for bit) or none (default tree)
  --host H --port P    serve: where to listen (default 127.0.0.1 and 8080). Any address that other
                       computers can reach needs a key in INK_API_KEY.
)";

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Args {
    std::string command, prompt, model;
    uint32_t ctx = 32768;
    Draft draft = Draft::TREE;
    ServeOptions options;
};

template <class T> T number(const std::string& name, const std::string& text, T low, T high) {
    T x{};
    const char* end = text.c_str();
    if constexpr (std::is_floating_point_v<T>)
        x = static_cast<T>(std::strtod(text.c_str(), const_cast<char**>(&end)));
    else
        end = std::from_chars(text.data(), text.data() + text.size(), x).ptr;
    if (text.empty() || end != text.data() + text.size() || !(x >= low && x <= high))
        throw UsageError("bad value for " + name + ": " + text);
    return x;
}

Args parse_args(int argc, char** argv) {
    Args a;
    ServeOptions& o = a.options;
    std::vector<std::string> words;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        const auto next = [&]() -> std::string {
            if (++i == argc) throw UsageError(k + " needs a value");
            return argv[i];
        };
        const auto real = [&](float low, float high) { return number<float>(k, next(), low, high); };
        const auto whole = [&](uint32_t low, uint32_t high) { return number<uint32_t>(k, next(), low, high); };
        if (k == "--model")
            a.model = next();
        else if (k == "--ctx")
            a.ctx = whole(256, 1 << 20);
        else if (k == "--temp")
            o.sampling.temperature = real(0, 100);
        else if (k == "--top-p")
            o.sampling.top_p = real(0, 1);
        else if (k == "--top-k")
            o.sampling.top_k = whole(0, UINT32_MAX);
        else if (k == "--seed")
            o.seed = number<uint64_t>(k, next(), 0, UINT64_MAX);
        else if (k == "--max-tokens")
            o.max_tokens = whole(1, UINT32_MAX);
        else if (k == "--draft") {
            const std::string mode = next();
            if (mode != "tree" && mode != "chain" && mode != "none") throw UsageError("unknown --draft " + mode);
            a.draft = mode == "tree" ? Draft::TREE : mode == "chain" ? Draft::CHAIN : Draft::NONE;
        } else if (k == "--host")
            o.host = next();
        else if (k == "--port")
            o.port = static_cast<uint16_t>(whole(0, 65535));
        else if (k == "--effort") {
            const std::string e = next();
            const bool digit = !e.empty() && e[0] >= '0' && e[0] <= '9';
            o.effort = parse_effort(digit ? json::Value(number<double>(k, e, 0, 1)) : json::Value(e));
        } else if (k.size() > 1 && k[0] == '-')
            throw UsageError("unknown option " + k);
        else
            words.push_back(k);
    }
    a.command = words.empty() ? "chat" : words[0];
    if (a.command == "run" && words.size() == 2)
        a.prompt = words[1];
    else if ((a.command != "serve" && a.command != "chat") || words.size() > 1)
        throw UsageError(a.command == "run" ? "run needs one prompt; quote it" : "unknown command " + a.command);
    if (a.model.empty()) {
        const char* home = std::getenv("HOME");
        a.model = std::string(home ? home : ".") + "/.cache/ink-metal/target";
    }
    return a;
}

volatile std::sig_atomic_t interrupted = 0;

// Writes the answer to standard output, and the reasoning and the speed to standard error. Returns the answer as a
// message for the next turn.
Message speak(Engine& engine, const Tokenizer& tokenizer, const Chat& chat, const Args& a) {
    const std::vector<uint32_t> prompt = render(tokenizer, chat);
    if (prompt.size() >= engine.capacity())
        throw std::runtime_error("the prompt has " + std::to_string(prompt.size()) +
                                 " tokens but the context only holds " + std::to_string(engine.capacity()) +
                                 "; raise --ctx");
    Sampling sampling = a.options.sampling;
    sampling.seed = a.options.seed ? *a.options.seed : std::random_device{}();
    sampling.repeat = a.options.seed.has_value();
    static const bool screen = isatty(1), color = isatty(2);
    const char *dim = color ? "\033[2m" : "", *plain = color ? "\033[0m" : "";
    Message m{"assistant", {}, "", ""};
    std::string content;
    bool line_open = false; // reasoning is on screen without a line break after it
    interrupted = 0;
    const auto old = std::signal(SIGINT, [](int) { interrupted = 1; });
    const auto on_event = [&](const Event& e) {
        std::string shown = e.text;
        // Control characters in an answer must not reach the terminal.
        const bool terminal = e.kind == Event::Reasoning ? color : screen;
        if (terminal)
            std::erase_if(shown, [](char c) { return (c >= 0 && c < 32 && c != '\n' && c != '\t') || c == 127; });
        if (e.kind == Event::Reasoning) {
            m.reasoning += e.text;
            fprintf(stderr, "%s%s%s", dim, shown.c_str(), plain);
            line_open = true;
            return;
        }
        if (std::exchange(line_open, false)) fputs("\n\n", stderr);
        content += e.text;
        fwrite(shown.data(), 1, shown.size(), stdout);
        fflush(stdout);
    };
    const Reply r =
        answer(engine, tokenizer, prompt, a.options.max_tokens, sampling, on_event, [] { return !interrupted; });
    std::signal(SIGINT, old);
    puts("");
    fflush(stdout);
    const Stats& s = r.stats;
    const uint32_t read = s.prompt - s.reused;
    fprintf(stderr, "%s[%u prompt tokens, %u reused, %.0f/s; %u new, %.1f/s, %.2f per step%s]%s\n", dim, s.prompt,
            s.reused, read / std::max(s.prefill_s, 1e-9), r.tokens, s.output / std::max(s.decode_s, 1e-9),
            static_cast<double>(s.output) / std::max(s.steps, 1u),
            r.ended       ? ""
            : interrupted ? "; interrupted"
                          : "; stopped at the token limit",
            plain);
    if (!content.empty()) m.content = {content};
    return m;
}

void chat(Engine& engine, const Tokenizer& tokenizer, const Args& a) {
    Chat c{{}, {}, a.options.effort};
    const bool screen = isatty(0);
    if (screen) puts("Inkling 2 Mini. /reset starts over, Ctrl-C stops an answer, Ctrl-D quits.");
    for (std::string line;;) {
        if (screen) fputs("\n> ", stdout);
        fflush(stdout);
        if (!std::getline(std::cin, line)) return;
        if (line.empty()) continue;
        if (line == "/reset") {
            c.messages.clear();
            continue;
        }
        c.messages.push_back({"user", {line}, "", ""});
        try {
            c.messages.push_back(speak(engine, tokenizer, c, a));
        } catch (const std::exception& e) {
            fprintf(stderr, "error: %s. /reset starts over.\n", e.what());
            c.messages.pop_back();
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        for (int i = 1; i < argc; i++)
            if (const std::string_view k = argv[i]; k == "-h" || k == "--help") {
                fputs(USAGE, stdout);
                return 0;
            }
        Args a = parse_args(argc, argv);
        if (a.prompt == "-") a.prompt.assign(std::istreambuf_iterator<char>(std::cin), {});
        const Tokenizer tokenizer(a.model);
        Engine engine(a.model, a.ctx, a.draft);
        if (a.command == "serve") serve(engine, tokenizer, a.options);
        if (a.command == "run")
            speak(engine, tokenizer, {{{"user", {a.prompt}, "", ""}}, {}, a.options.effort}, a);
        else
            chat(engine, tokenizer, a);
        return 0;
    } catch (const UsageError& e) {
        fprintf(stderr, "ink: %s\n\n%s", e.what(), USAGE);
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "ink: %s\n", e.what());
        return 1;
    }
}
