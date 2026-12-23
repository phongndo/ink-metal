// Products with the dense weights, rounded from BF16 to int8 in RAM when they
// are added.
#pragma once
#include "gpu.hpp"
#include <vector>

class Dense {
public:
    // Both arguments must outlive this object.
    Dense(Gpu& gpu, const Checkpoint& weights);
    struct Part {
        std::string tensor; // [outputs, columns], BF16
        uint32_t input = 0; // which of the three inputs it multiplies
    };
    // Registers matrices with equally many columns whose products are computed
    // together, in one dispatch.
    // `small` keeps them in 4.5 instead of 8 bits per weight, for
    // passes of at most 16 rows.
    uint32_t add(const std::vector<Part>& parts, bool small = false);
    // Where a part's outputs start in a row of y, and the length of that row.
    // Parts are padded to 32 outputs.
    [[nodiscard]] uint32_t offset(uint32_t id, size_t part) const { return groups_.at(id).offsets.at(part); }
    [[nodiscard]] uint32_t width(uint32_t id) const { return groups_.at(id).width; }
    // Reads the inputs, [rows, columns] half each at its byte offset in x, and
    // writes y, [rows, width] half. The encoder needs a barrier before and after.
    // `stride` is the length of a row of x if it is not the number of columns.
    void encode(MTL::ComputeCommandEncoder* e, uint32_t id, uint32_t rows, MTL::Buffer* x, const size_t x_offsets[3],
                MTL::Buffer* y, size_t y_offset, uint32_t stride = 0) const;
    [[nodiscard]] size_t weight_bytes() const;

private:
    struct Group {
        uint32_t columns = 0, width = 0;
        bool small = false;
        std::vector<uint32_t> offsets;
        NS::SharedPtr<MTL::Buffer> weight, scale,
            input; // tiles of 32 outputs, scale per output, input per tile
    };
    Gpu& gpu_;
    const Checkpoint& weights_;
    std::vector<Group> groups_;
    NS::SharedPtr<MTL::Buffer> rounded_,
        steps_; // the inputs of a prompt as int8, and their scales
    NS::SharedPtr<MTL::Library> library_;
    NS::SharedPtr<MTL::ComputePipelineState> scale_, pack_[2], round_, rounded_products_,
        products_[2][2]; // pack: [small], products: [small][few outputs]
};
