#include "server.hpp"
#include "session.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <poll.h>
#include <random>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

using json::Array;
using json::Object;
using json::Value;
using namespace std::chrono_literals;

namespace {
constexpr const char* MODEL = "inkling-2-mini";
constexpr size_t MAX_HEAD = 64 << 10, MAX_BODY = 16 << 20;
constexpr int MAX_CLIENTS = 64;
constexpr auto READ_TIME = 60s, SEND_TIME = 10s;

struct HttpError : std::runtime_error {
    int status;
    const char* code;
    HttpError(int s, const char* c, const std::string& message) : std::runtime_error(message), status(s), code(c) {}
};

struct Request {
    std::string method, path, body;
    std::map<std::string, std::string> headers;
    std::string header(const char* name) const {
        const auto it = headers.find(name);
        return it == headers.end() ? "" : it->second;
    }
};

Value error_body(const char* type, const char* code, const char* message) {
    return Object{{"error", Object{{"message", message}, {"type", type}, {"param", nullptr}, {"code", code}}}};
}

std::string response(int status, const Value& body) {
    static const std::map<int, const char*> names{{200, "OK"},
                                                  {400, "Bad Request"},
                                                  {401, "Unauthorized"},
                                                  {403, "Forbidden"},
                                                  {404, "Not Found"},
                                                  {405, "Method Not Allowed"},
                                                  {408, "Request Timeout"},
                                                  {411, "Length Required"},
                                                  {413, "Content Too Large"},
                                                  {431, "Request Header Fields Too Large"},
                                                  {503, "Service Unavailable"}};
    const auto name = names.find(status);
    const std::string text = json::dump(body);
    return "HTTP/1.1 " + std::to_string(status) + " " + (name == names.end() ? "Internal Server Error" : name->second) +
           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(text.size()) +
           "\r\nConnection: close\r\n\r\n" + text;
}

// One client. Each connection carries one request.
class Client {
public:
    explicit Client(int fd) : fd_(fd) {
        const timeval t{SEND_TIME.count(), 0};
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
    }
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    ~Client() {
        // Closing with unread input would reset the connection and could destroy the response on its way.
        shutdown(fd_, SHUT_WR);
        const auto end = std::chrono::steady_clock::now() + 1s;
        while (read_some(end) > 0) {
        }
        close(fd_);
    }

    void send(std::string_view s) {
        while (open_ && !s.empty()) {
            const ssize_t n = ::send(fd_, s.data(), s.size(), 0);
            if (n > 0)
                s.remove_prefix(n);
            else if (n == 0 || errno != EINTR)
                open_ = false;
        }
    }
    // Whether the client still waits for its answer.
    bool here() {
        char c;
        // NOLINTNEXTLINE(clang-analyzer-unix.BlockInCriticalSection): MSG_DONTWAIT does not block
        const ssize_t n = recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR)) open_ = false;
        return open_;
    }

    // False if the client left without a request.
    bool read_head(Request& r) {
        size_t end, seen = 0;
        while ((end = in_.find("\r\n\r\n", seen)) == in_.npos) {
            seen = in_.size() < 3 ? 0 : in_.size() - 3;
            if (in_.size() > MAX_HEAD) throw HttpError(431, "headers_too_large", "the request headers are too large");
            if (!read_more()) return false;
        }
        const std::string_view head = std::string_view(in_).substr(0, end + 2);
        const std::string_view line = head.substr(0, head.find("\r\n"));
        const size_t a = line.find(' '), b = line.find(' ', a + 1);
        if (b == line.npos || !line.substr(b + 1).starts_with("HTTP/1.")) throw bad("this is not an HTTP/1.1 request");
        r.method = line.substr(0, a);
        r.path = line.substr(a + 1, b - a - 1);
        r.path.resize(std::min(r.path.find('?'), r.path.size()));
        for (size_t i = line.size() + 2; i < head.size();) {
            const std::string_view h = head.substr(i, head.find("\r\n", i) - i);
            i += h.size() + 2;
            const size_t colon = h.find(':');
            if (colon == h.npos) throw bad("a request header has no colon");
            std::string name(h.substr(0, colon));
            for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const size_t first = h.find_first_not_of(" \t", colon + 1), last = h.find_last_not_of(" \t");
            const std::string value(first == h.npos ? "" : h.substr(first, last + 1 - first));
            const auto [it, added] = r.headers.emplace(std::move(name), value);
            if (!added && it->first == "content-length") throw bad("Content-Length appears twice");
        }
        in_.erase(0, end + 4);
        return true;
    }
    bool read_body(Request& r) {
        if (r.headers.contains("transfer-encoding"))
            throw HttpError(411, "length_required", "send a Content-Length instead of a chunked body");
        const std::string length = r.header("content-length");
        size_t n = 0;
        const auto [end, error] = std::from_chars(length.data(), length.data() + length.size(), n);
        if (error == std::errc::result_out_of_range || n > MAX_BODY)
            throw HttpError(413, "request_too_large",
                            "the request is larger than " + std::to_string(MAX_BODY) + " bytes");
        if (length.empty() || error != std::errc() || end != length.data() + length.size())
            throw HttpError(411, "length_required", "the request needs a valid Content-Length");
        if (r.headers.contains("expect") && in_.size() < n) send("HTTP/1.1 100 Continue\r\n\r\n");
        while (in_.size() < n)
            if (!read_more()) return false;
        r.body = in_.substr(0, n);
        return true;
    }
    static HttpError bad(const std::string& message) { return {400, "invalid_request", message}; }

private:
    ssize_t read_some(std::chrono::steady_clock::time_point end) {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(end - std::chrono::steady_clock::now());
        pollfd p{fd_, POLLIN, 0};
        if (left <= 0ms || poll(&p, 1, static_cast<int>(left.count())) <= 0) return -1;
        return recv(fd_, buffer_.data(), buffer_.size(), 0);
    }
    bool read_more() {
        const ssize_t n = read_some(deadline_);
        if (n < 0 && std::chrono::steady_clock::now() >= deadline_)
            throw HttpError(408, "timeout", "the request took too long to arrive");
        if (n > 0) in_.append(buffer_.data(), n);
        return n > 0;
    }

    int fd_;
    bool open_ = true;
    std::string in_;
    std::vector<char> buffer_ = std::vector<char>(64 << 10);
    std::chrono::steady_clock::time_point deadline_ = std::chrono::steady_clock::now() + READ_TIME;
};

// Cuts the text at the first stop string. Holds back text that could be the start of one.
class StopFilter {
public:
    std::vector<std::string> stops;
    bool hit = false;
    std::string feed(std::string_view text, bool end = false) {
        held_ += text;
        size_t cut = held_.npos, keep = 0;
        for (const std::string& s : stops) {
            cut = std::min(cut, held_.find(s));
            for (size_t k = std::min(s.size() - 1, held_.size()); k > keep; k--)
                if (std::string_view(s).starts_with(std::string_view(held_).substr(held_.size() - k))) keep = k;
        }
        hit = cut != held_.npos;
        std::string out = held_.substr(0, hit ? cut : held_.size() - (end ? 0 : keep));
        held_.erase(0, hit ? held_.size() : out.size());
        return out;
    }

private:
    std::string held_;
};

struct Settings {
    Chat chat;
    Sampling sampling;
    uint32_t max_tokens;
    bool stream = false, usage = false, one_call = false;
    StopFilter stop = {};
};

bool flag(const Value& object, const char* key, bool otherwise) {
    const Value* v = object.find(key);
    return v && !v->null() ? v->get<bool>(key) : otherwise;
}
// Reads a number into `out` if it is there.
template <class T> void number(const Value& object, const char* key, T& out, T low, T high) {
    const Value* v = object.find(key);
    if (!v || v->null()) return;
    const std::string& text = v->get<json::Number>(key).text;
    T x{};
    if constexpr (std::is_floating_point_v<T>)
        x = static_cast<T>(v->number(key));
    else if (std::from_chars(text.data(), text.data() + text.size(), x).ptr != text.data() + text.size())
        throw std::runtime_error(std::string(key) + " must be a whole number");
    if (!(x >= low && x <= high)) throw std::runtime_error(std::string(key) + " is out of range");
    out = x;
}

Settings parse_settings(const Value& q, const ServeOptions& options) {
    q.get<Object>("the request");
    // Refuse what would change the answer, instead of ignoring it.
    for (const char* key : {"logprobs", "logit_bias", "presence_penalty", "frequency_penalty", "functions"})
        if (const Value* v = q.find(key); v && v->truthy())
            throw std::runtime_error(std::string(key) + " is not supported");
    if (const Value* f = q.find("response_format");
        f && f->truthy() && f->at("type").get<std::string>("type") != "text")
        throw std::runtime_error("only the text response_format is supported");
    int64_t choices = 1;
    number<int64_t>(q, "n", choices, 1, INT64_MAX);
    if (choices != 1) throw std::runtime_error("n must be 1");

    Settings s{parse_chat(q), options.sampling, options.max_tokens};
    if (s.chat.messages.empty()) throw std::runtime_error("messages is empty");
    if (const Value* e = q.find("reasoning_effort"); !e || e->null()) s.chat.effort = options.effort;
    if (const Value* c = q.find("tool_choice"); c && !c->null()) {
        const auto* choice = c->as<std::string>();
        if (choice && *choice == "none")
            s.chat.tools.clear();
        else if (!choice || *choice != "auto")
            throw std::runtime_error("tool_choice must be \"auto\" or \"none\"");
    }
    number(q, "temperature", s.sampling.temperature, 0.0f, 100.0f);
    number(q, "top_p", s.sampling.top_p, 0.0f, 1.0f);
    number(q, "top_k", s.sampling.top_k, 0u, UINT32_MAX);
    int64_t seed = static_cast<int64_t>(options.seed ? *options.seed : std::random_device{}());
    number(q, "seed", seed, INT64_MIN, INT64_MAX);
    s.sampling.seed = static_cast<uint64_t>(seed);
    const Value* own = q.find("seed");
    s.sampling.repeat = options.seed || (own && !own->null());
    for (const char* key : {"max_tokens", "max_completion_tokens"}) number(q, key, s.max_tokens, 1u, UINT32_MAX);
    s.stream = flag(q, "stream", false);
    if (const Value* o = q.find("stream_options")) s.usage = flag(*o, "include_usage", false);
    s.one_call = !flag(q, "parallel_tool_calls", true);
    if (const Value* stop = q.find("stop"); stop && !stop->null()) {
        if (const auto* one = stop->as<std::string>())
            s.stop.stops = {*one};
        else
            for (const Value& x : stop->get<Array>("stop")) s.stop.stops.push_back(x.get<std::string>("stop"));
        std::erase(s.stop.stops, "");
    }
    return s;
}

std::string random_id(const char* prefix) {
    std::random_device random;
    std::string id = prefix;
    for (int i = 0; i < 24; i++) id += "0123456789abcdef"[random() & 15];
    return id;
}

class Server {
public:
    Server(Engine& engine, const Tokenizer& tokenizer, const ServeOptions& options)
        : engine_(engine), tokenizer_(tokenizer), options_(options) {
        if (const char* key = std::getenv("INK_API_KEY")) key_ = key;
    }
    [[noreturn]] void run();

private:
    void handle(Client& client);
    void complete(Client& client, const std::string& body);
    void check_access(const Request& r) const;

    Engine& engine_;
    const Tokenizer& tokenizer_;
    const ServeOptions& options_;
    std::string key_;
    std::mutex turn_; // held while the engine works
    std::atomic<int> clients_ = 0;
};

void Server::check_access(const Request& r) const {
    // Otherwise any web page could use the server through the browser of somebody on this computer.
    if (const std::string origin = r.header("origin"); !origin.empty()) {
        const size_t host = origin.find("://");
        const std::string_view rest = std::string_view(origin).substr(host == origin.npos ? 0 : host + 3);
        const std::string_view name = rest.substr(0, rest.rfind(':'));
        if (name != "localhost" && name != "127.0.0.1" && name != "[::1]")
            throw HttpError(403, "forbidden", "requests from web pages are not allowed");
    }
    if (key_.empty()) return;
    const std::string got = r.header("authorization"), want = "Bearer " + key_;
    size_t wrong = got.size() ^ want.size(); // takes the same time wherever the first difference is
    for (size_t i = 0; i < want.size(); i++) wrong |= static_cast<size_t>(want[i] ^ (i < got.size() ? got[i] : 0));
    if (wrong) throw HttpError(401, "invalid_api_key", "missing or wrong API key");
}

void Server::complete(Client& client, const std::string& body) {
    Settings s;
    std::vector<uint32_t> prompt;
    try {
        std::string text;
        utf8::clean(body, text);
        s = parse_settings(json::parse(text), options_);
        prompt = render(tokenizer_, s.chat);
    } catch (const std::runtime_error& e) {
        throw Client::bad(e.what());
    }
    if (prompt.size() >= engine_.capacity())
        throw HttpError(400, "context_length_exceeded",
                        "the prompt has " + std::to_string(prompt.size()) + " tokens but the context only holds " +
                            std::to_string(engine_.capacity()) +
                            "; shorten it or start the server with a larger --ctx");

    std::unique_lock turn(turn_);
    if (!client.here()) return;
    const std::string id = random_id("chatcmpl-");
    const auto wrap = [&](const char* key, Value choice) {
        Array choices;
        if (!choice.null())
            choices.push_back(Object{{"index", 0}, {key, std::move(choice)}, {"finish_reason", nullptr}});
        return Object{{"id", id},
                      {"object", s.stream ? "chat.completion.chunk" : "chat.completion"},
                      {"created", time(nullptr)},
                      {"model", MODEL},
                      {"choices", std::move(choices)}};
    };
    const auto put = [&](const Value& v) { client.send("data: " + json::dump(v) + "\n\n"); };
    const auto finish = [](Object& o, const char* reason) {
        std::get<Object>(std::get<Array>(o.back().second.v)[0].v).back().second = reason;
    };

    std::string reasoning, content;
    Array calls;
    const auto say = [&](std::string text) {
        if (text.empty()) return;
        if (s.stream) put(wrap("delta", Object{{"content", text}}));
        content += text;
    };
    const auto on_event = [&](const Event& e) {
        if (s.stop.hit || (s.one_call && !calls.empty())) return;
        if (e.kind == Event::Reasoning) {
            if (s.stream) put(wrap("delta", Object{{"reasoning_content", e.text}}));
            reasoning += e.text;
        } else if (e.kind == Event::Text)
            say(s.stop.feed(e.text));
        else {
            say(s.stop.feed("", true));
            Object call{{"index", calls.size()},
                        {"id", random_id("call_")},
                        {"type", "function"},
                        {"function", Object{{"name", e.call.name}, {"arguments", json::dump(e.call.args)}}}};
            if (s.stream)
                put(wrap("delta", Object{{"tool_calls", Array{call}}}));
            else
                call.erase(call.begin()); // only the parts of a stream have an index
            calls.emplace_back(std::move(call));
        }
    };
    if (s.stream) {
        client.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n");
        put(wrap("delta", Object{{"role", "assistant"}, {"content", ""}}));
    }
    Reply reply;
    try {
        reply = answer(engine_, tokenizer_, prompt, s.max_tokens, s.sampling, on_event,
                       [&] { return client.here() && !s.stop.hit && !(s.one_call && !calls.empty()); });
    } catch (const std::exception& e) {
        if (!s.stream) throw;
        fprintf(stderr, "error: %s\n", e.what());
        return put(error_body("server_error", "engine_error", e.what()));
    }
    turn.unlock();
    if (!s.stop.hit) say(s.stop.feed("", true));

    const Stats& t = reply.stats;
    const uint32_t read = t.prompt - t.reused;
    const double read_rate = read / std::max(t.prefill_s, 1e-9), rate = t.output / std::max(t.decode_s, 1e-9);
    const auto account = [&](Object& o) {
        o.emplace_back("usage",
                       Object{{"prompt_tokens", t.prompt},
                              {"completion_tokens", reply.tokens},
                              {"total_tokens", t.prompt + reply.tokens},
                              {"prompt_tokens_details", Object{{"cached_tokens", t.reused}}},
                              {"completion_tokens_details", Object{{"reasoning_tokens", reply.reasoning_tokens}}}});
        o.emplace_back("timings", Object{{"prompt_n", read},
                                         {"prompt_ms", t.prefill_s * 1e3},
                                         {"prompt_per_second", read_rate},
                                         {"predicted_n", t.output},
                                         {"predicted_ms", t.decode_s * 1e3},
                                         {"predicted_per_second", rate}});
    };
    const char* reason = !calls.empty() ? "tool_calls" : reply.ended || s.stop.hit ? "stop" : "length";
    if (s.stream) {
        Object last = wrap("delta", Object{});
        finish(last, reason);
        put(last);
        if (s.usage) {
            Object usage = wrap("delta", nullptr);
            account(usage);
            put(usage);
        }
        client.send("data: [DONE]\n\n");
    } else {
        Object message{{"role", "assistant"},
                       {"content", content.empty() && !calls.empty() ? Value() : Value(content)}};
        if (!reasoning.empty()) message.emplace_back("reasoning_content", reasoning);
        if (!calls.empty()) message.emplace_back("tool_calls", calls);
        Object whole = wrap("message", std::move(message));
        finish(whole, reason);
        account(whole);
        client.send(response(200, whole));
    }
    fprintf(stderr, "%u prompt tokens (%u reused) at %.0f/s, %u new at %.1f/s, %s\n", t.prompt, t.reused, read_rate,
            reply.tokens, rate, client.here() ? reason : "client left");
}

void Server::handle(Client& client) {
    Request r;
    if (!client.read_head(r)) return;
    check_access(r);
    const bool models = r.path == "/v1/models";
    if (!models && r.path != "/v1/chat/completions") throw HttpError(404, "not_found", "there is no " + r.path);
    if (r.method != (models ? "GET" : "POST"))
        throw HttpError(405, "method_not_allowed", r.path + " does not take " + r.method);
    if (models) {
        const Object model{{"id", MODEL},
                           {"object", "model"},
                           {"created", 0},
                           {"owned_by", "thinkingmachines"},
                           {"context_length", engine_.capacity()}};
        client.send(response(200, Object{{"object", "list"}, {"data", Array{model}}}));
    } else if (client.read_body(r))
        complete(client, r.body);
}

void Server::run() {
    signal(SIGPIPE, SIG_IGN); // a client that leaves must not end the process
    addrinfo hints{}, *found = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port = std::to_string(options_.port);
    if (const int e = getaddrinfo(options_.host.c_str(), port.c_str(), &hints, &found))
        throw std::runtime_error(options_.host + ": " + gai_strerror(e));
    const std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> address(found, freeaddrinfo);
    const auto* v4 = reinterpret_cast<const sockaddr_in*>(found->ai_addr);
    const auto* v6 = reinterpret_cast<const sockaddr_in6*>(found->ai_addr);
    const bool local =
        found->ai_family == AF_INET ? ntohl(v4->sin_addr.s_addr) >> 24 == 127 : IN6_IS_ADDR_LOOPBACK(&v6->sin6_addr);
    if (!local && key_.empty())
        throw std::runtime_error("other computers can reach " + options_.host + "; set INK_API_KEY to require a key");
    const int listener = socket(found->ai_family, SOCK_STREAM, 0), on = 1;
    if (listener < 0) throw std::runtime_error(std::string("cannot open a socket: ") + strerror(errno));
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    if (bind(listener, found->ai_addr, found->ai_addrlen) || listen(listener, 64))
        throw std::runtime_error("cannot listen on " + options_.host + ":" + port + ": " + strerror(errno));
    sockaddr_storage bound{}; // with port 0 the system picks one
    socklen_t size = sizeof bound;
    getsockname(listener, reinterpret_cast<sockaddr*>(&bound), &size);
    fprintf(stderr, "listening on http://%s:%u/v1 (model %s, %u tokens of context)\n", options_.host.c_str(),
            ntohs(reinterpret_cast<const sockaddr_in*>(&bound)->sin_port), MODEL, engine_.capacity());

    for (;;) {
        const int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) {
            std::this_thread::sleep_for(10ms); // most likely out of file descriptors
            continue;
        }
        if (clients_++ >= MAX_CLIENTS) {
            const std::string busy = response(503, error_body("server_error", "overloaded", "too many clients"));
            ::send(fd, busy.data(), busy.size(), 0);
            close(fd);
            clients_--;
            continue;
        }
        std::thread([this, fd] {
            {
                Client client(fd);
                try {
                    handle(client);
                } catch (const HttpError& e) {
                    client.send(response(e.status, error_body("invalid_request_error", e.code, e.what())));
                } catch (const std::exception& e) {
                    fprintf(stderr, "error: %s\n", e.what());
                    client.send(response(500, error_body("server_error", "internal_error", e.what())));
                }
            }
            clients_--;
        }).detach();
    }
}
} // namespace

void serve(Engine& engine, const Tokenizer& tokenizer, const ServeOptions& options) {
    Server(engine, tokenizer, options).run();
}
