// The CPU's copy of the noise in src/shaders/head.metal.
#pragma once
#include <cmath>
#include <cstdint>

inline float gumbel(uint32_t seed, uint32_t position, uint32_t token) {
    uint32_t x = (position * 0x9E3779B1U) ^ (token * 0x85EBCA77U + seed);
    x = (x ^ (x >> 16)) * 0x85EBCA6BU;
    x = (x ^ (x >> 13)) * 0xC2B2AE35U;
    x ^= x >> 16;
    const float u = (float(x) + 0.5F) * 0x1p-32F * (1.0F - 0x1p-24F);
    return -std::log(-std::log1p(-u));
}
