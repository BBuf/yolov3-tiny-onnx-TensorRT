#pragma once

#include "NvInfer.h"
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace tiny_sample {

#if NV_TENSORRT_MAJOR == 6
// TensorRT 6 implicit-batch dimensions omit the leading batch of one.
// Reject incompatible inputs before using the hard-coded C++ decoder.
inline bool matches(const nvinfer1::ICudaEngine& engine, int index,
                    bool input, int channels, int side) {
    const auto dims = engine.getBindingDimensions(index);
    return engine.bindingIsInput(index) == input &&
           engine.getBindingDataType(index) == nvinfer1::DataType::kFLOAT &&
           engine.getBindingFormat(index) == nvinfer1::TensorFormat::kLINEAR &&
           dims.nbDims == 3 && dims.d[0] == channels &&
           dims.d[1] == side && dims.d[2] == side;
}

inline bool matches_detector(const nvinfer1::ICudaEngine& engine) {
    return engine.getNbBindings() == 3 &&
           matches(engine, 0, true, 3, 416) &&
           matches(engine, 1, false, 54, 13) &&
           matches(engine, 2, false, 54, 26);
}

#endif

// Enable headless verification only when the caller requests a raw output.
inline bool dump_heads(const float* values, std::size_t count) {
    const char* path = std::getenv("TINY_SAMPLE_DUMP");
    if (!path || !*path) return false;
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values), count * sizeof(float));
    file.close();
    if (!file) throw std::runtime_error("Unable to save detector outputs");
    return true;
}

}  // namespace tiny_sample
