// Files that are built into the program.
#pragma once
#include <string>
#include <string_view>

// The source of src/shaders/NAME.metal with types.h in it. If INK_SHADERS names a folder, it is read from there, to try
// changes without building.
std::string shader_source(const std::string& name);
// What the output head needs to know about the model's states, see head.hpp.
std::string_view head_basis();
