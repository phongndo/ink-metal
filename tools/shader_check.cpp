// Compiles every shader and all its kernels with warnings as errors. Needs no weights and runs no GPU work.
// usage: shader_check FILE.metal...
#include "gpu.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>

static std::string read(const std::string& path) {
    const std::ifstream f(path);
    if (!f) throw std::runtime_error("missing " + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) try {
    const Gpu gpu;
    int bad = 0;
    for (int i = 1; i < argc; i++) {
        const std::string path = argv[i], include = "#include \"types.h\"\n";
        std::string source = read(path);
        if (const size_t at = source.find(include); at != std::string::npos) {
            std::string types = read(path.substr(0, path.rfind('/')) + "/types.h");
            const std::string once = "#pragma once\n";
            types.erase(types.find(once), once.size());
            source.replace(at, include.size(), types);
        }
        source.insert(0, "#pragma clang diagnostic error \"-Wall\"\n");
        const auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        options->setLanguageVersion(MTL::LanguageVersion4_0);
        NS::Error* error = nullptr;
        const auto library = NS::TransferPtr(
            gpu.device->newLibrary(NS::String::string(source.c_str(), NS::UTF8StringEncoding), options.get(), &error));
        if (!library || error) {
            printf("%s: %s\n", path.c_str(), error ? error->localizedDescription()->utf8String() : "unknown error");
            bad++;
            continue;
        }
        const auto* names = library->functionNames();
        printf("%s: %lu kernels\n", path.c_str(), static_cast<unsigned long>(names->count()));
    }
    return bad != 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
