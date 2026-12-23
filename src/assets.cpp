#include "assets.hpp"
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#pragma clang diagnostic ignored "-Wc23-extensions" // #embed

namespace {
constexpr char ATTEND[] = {
#embed "shaders/attend.metal"
};
constexpr char CORE[] = {
#embed "shaders/core.metal"
};
constexpr char DENSE[] = {
#embed "shaders/dense.metal"
};
constexpr char DRAFT[] = {
#embed "shaders/draft.metal"
};
constexpr char HEAD[] = {
#embed "shaders/head.metal"
};
constexpr char MOE[] = {
#embed "shaders/moe.metal"
};
constexpr char TYPES[] = {
#embed "shaders/types.h"
};
constexpr unsigned char BASIS[] = {
#embed "head.basis"
};
template <size_t N> constexpr std::string_view text(const char (&file)[N]) {
    return {file, N};
}
constexpr std::pair<std::string_view, std::string_view> FILES[] = {
    {"attend.metal", text(ATTEND)}, {"core.metal", text(CORE)}, {"dense.metal", text(DENSE)},
    {"draft.metal", text(DRAFT)},   {"head.metal", text(HEAD)}, {"moe.metal", text(MOE)},
    {"types.h", text(TYPES)}};

std::string file(const std::string& name) {
    if (const char* folder = getenv("INK_SHADERS")) {
        const std::ifstream f(folder + ("/" + name));
        if (!f) throw std::runtime_error("missing " + name + " in " + folder);
        std::stringstream s;
        s << f.rdbuf();
        return s.str();
    }
    for (const auto& [known, content] : FILES)
        if (known == name) return std::string(content);
    throw std::runtime_error("no shader " + name);
}
} // namespace

std::string shader_source(const std::string& name) {
    std::string source = file(name + ".metal");
    const std::string include = "#include \"types.h\"\n", once = "#pragma once\n";
    if (const size_t at = source.find(include); at != std::string::npos) {
        std::string types = file("types.h");
        types.erase(types.find(once), once.size());
        source.replace(at, include.size(), types);
    }
    return source;
}

std::string_view head_basis() {
    return {reinterpret_cast<const char*>(BASIS), sizeof BASIS};
}
