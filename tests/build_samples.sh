#!/usr/bin/env bash
# Build both existing programs in a Linux TensorRT installation.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^(6|10)$ ]]; then
    echo "Usage: bash tests/build_samples.sh <6|10> <output-dir>" >&2
    exit 2
fi

major=$1
out=$2
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
: "${CUDA_HOME:=/usr/local/cuda}"
: "${TENSORRT_INCLUDE:=/usr/include/x86_64-linux-gnu}"
: "${TENSORRT_LIB:=/usr/lib/x86_64-linux-gnu}"
: "${OPENCV_INCLUDE:=/usr/include/opencv4}"
: "${OPENCV_LIB:=/usr/lib/x86_64-linux-gnu}"
extra=()
if [[ $major == 6 ]]; then
    : "${TRT_SAMPLE_COMMON:?Set TRT_SAMPLE_COMMON to TensorRT 6 samples/common}"
    extra=("-I$TRT_SAMPLE_COMMON" "$TRT_SAMPLE_COMMON/logger.cpp"
           -l:libnvonnxparser_runtime.so.6)
fi

for mode in fp32 int8; do
    "${CXX:-g++}" -std=c++17 -O1 -DTINY_SAMPLE_NO_GUI \
        -I"$OPENCV_INCLUDE" -I"$TENSORRT_INCLUDE" -I"$CUDA_HOME/include" \
        "$root/yolov3-tiny-trt-$mode.cpp" -o "$out/sample$major-$mode" \
        -L"$TENSORRT_LIB" -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib" -L"$OPENCV_LIB" \
        "${extra[@]}" "-l:libnvinfer.so.$major" "-l:libnvonnxparser.so.$major" \
        -lcudart -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -ldl -lpthread
done
