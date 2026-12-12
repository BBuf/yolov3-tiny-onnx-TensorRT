#pragma once

#include <string>

namespace tiny_sample {
enum class Mode { fp32, int8 };

inline std::string engine_path(const std::string& model, Mode mode) {
    return model + (mode == Mode::fp32 ? ".fp32.trt" : ".int8.trt");
}

inline std::string image_path(int argc, char** argv) {
    return argc > 1 ? argv[1] : "1.jpg";
}

template <class Builder>
void configure_precision(Builder& builder, Mode mode) {
    builder.setFp16Mode(false);
    builder.setInt8Mode(mode == Mode::int8);
}
}  // namespace tiny_sample
