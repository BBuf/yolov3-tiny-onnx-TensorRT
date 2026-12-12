#pragma once

#include <functional>
#include <iostream>
#include <fstream>
#include <memory>
#include <vector>
#include <iterator>
#include <stdexcept>
#include <cuda_runtime_api.h>
#include "NvInfer.h"
#include "NvOnnxParser.h"
#include "sample_config.h"
#include "sample_io.h"

namespace tiny_sample {

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << message << std::endl;
    }
};

struct Stream {
    cudaStream_t value{};
    Stream() { check_cuda(cudaStreamCreate(&value)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Buffer {
    void* value{};
    ~Buffer() { if (value) cudaFree(value); }
};

inline std::string cache_prefix10(const std::string& model, Mode mode) {
    return model + (mode == Mode::int8 ? ".trt10.minmax" : ".trt10");
}

// A separate TensorRT 10 path for the same two sample programs.
// TensorRT 10 includes the batch dimension in each tensor's shape.
inline std::vector<float> execute10(const std::string& model, Mode mode,
        const std::vector<float>& input, nvinfer1::IInt8Calibrator* calibrator,
        std::function<bool()> calibration_failed = {}) {
    using namespace nvinfer1;
    Logger logger;
    Stream stream;
    const std::string path = engine_path(cache_prefix10(model, mode), mode);
    std::vector<char> plan;
    std::ifstream saved(path, std::ios::binary);
    if (saved) {
        std::cout << "loading filename from:" << path << std::endl;
        plan.assign(std::istreambuf_iterator<char>(saved), std::istreambuf_iterator<char>());
    } else {
        std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
        if (!builder) throw std::runtime_error("TensorRT builder creation failed");
        std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));
        std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
        if (!network || !config) throw std::runtime_error("TensorRT network creation failed");
        std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
        if (!parser || !parser->parseFromFile(model.c_str(), int(ILogger::Severity::kWARNING)))
            throw std::runtime_error("ONNX parse failed");
        config->clearFlag(BuilderFlag::kTF32);
        config->clearFlag(BuilderFlag::kFP16);
        config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);
        config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);
        if (mode == Mode::int8) {
            config->setFlag(BuilderFlag::kINT8);
            config->setInt8Calibrator(calibrator);
        }
        std::cout << "start building engine " << path << std::endl;
        std::unique_ptr<IHostMemory> built(builder->buildSerializedNetwork(*network, *config));
        if (calibration_failed && calibration_failed())
            throw std::runtime_error("Calibration failed, refusing to cache a partial plan");
        if (!built) throw std::runtime_error("TensorRT 10 build failed");
        const char* bytes = static_cast<const char*>(built->data());
        plan.assign(bytes, bytes + built->size());
    }
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    if (!runtime || plan.empty()) throw std::runtime_error("No runtime or plan");
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(plan.data(), plan.size()));
    if (!engine || engine->getNbIOTensors() != 3) throw std::runtime_error("Invalid plan");
    std::unique_ptr<IExecutionContext> context(engine->createExecutionContext());
    if (!context) throw std::runtime_error("No execution context");
    const int sides[] = {416, 13, 26};
    const int channels[] = {3, 54, 54};
    const size_t sizes[] = {3 * 416 * 416, 54 * 13 * 13, 54 * 26 * 26};
    if (input.size() != sizes[0]) throw std::runtime_error("Invalid input size");
    Buffer buffers[3];
    for (int i = 0; i < 3; ++i) {
        const auto* name = engine->getIOTensorName(i);
        const auto dims = engine->getTensorShape(name);
        if (engine->getTensorIOMode(name) != (i == 0 ? TensorIOMode::kINPUT : TensorIOMode::kOUTPUT)
            || engine->getTensorDataType(name) != DataType::kFLOAT
            || engine->getTensorFormat(name) != TensorFormat::kLINEAR
            || dims.nbDims != 4 || dims.d[0] != 1 || dims.d[1] != channels[i]
            || dims.d[2] != sides[i] || dims.d[3] != sides[i])
            throw std::runtime_error("Expected float NCHW image and two 13-class heads");
        check_cuda(cudaMalloc(&buffers[i].value, sizes[i] * sizeof(float)));
        if (!context->setTensorAddress(name, buffers[i].value))
            throw std::runtime_error("Invalid tensor address");
    }
    if (!saved.is_open()) {
        std::ofstream out(path, std::ios::binary);
        out.write(plan.data(), plan.size());
        out.close();
        if (!out) throw std::runtime_error("Could not write plan");
    }
    std::vector<float> output(sizes[1] + sizes[2]);
    check_cuda(cudaMemcpyAsync(buffers[0].value, input.data(), sizes[0]*sizeof(float),
                               cudaMemcpyHostToDevice, stream.value));
    if (!context->enqueueV3(stream.value)) throw std::runtime_error("TensorRT execution failed");
    for (int i = 1; i <= 2; ++i)
        check_cuda(cudaMemcpyAsync(output.data() + (i == 1 ? 0 : sizes[1]), buffers[i].value,
                                   sizes[i]*sizeof(float), cudaMemcpyDeviceToHost, stream.value));
    check_cuda(cudaStreamSynchronize(stream.value));
    if (const char* dump = std::getenv("TINY_SAMPLE_DUMP")) {
        std::unique_ptr<IEngineInspector> inspector(engine->createEngineInspector());
        if (inspector) {
            std::ofstream log(std::string(dump) + ".json");
            log << inspector->getEngineInformation(LayerInformationFormat::kJSON);
        }
    }
    return output;
}
}
