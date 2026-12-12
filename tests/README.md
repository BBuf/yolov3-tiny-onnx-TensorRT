# Checking the two sample programs

A synthetic model makes every head value predictable. A separate experiment with pretrained weights measures how far the raw heads move under quantization. Neither test can establish the historical detector's accuracy.

## CPU reference

Run from the repository root. The C++11 test uses a recording builder to check the TensorRT 6 flags, cache filenames and bundled image paths. The Python test uses ONNX Runtime on CPU. These are the two checks in [CI](../.github/workflows/sample-config.yml).

```sh
c++ -std=c++11 tests/config.cpp -o /tmp/tiny-config
/tmp/tiny-config
/tmp/tiny-config 2.jpg
/tmp/tiny-config 3.jpg
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.2.6 onnx==1.19.1 onnxruntime==1.23.2
python tests/verify_heads.py
```

[verify_heads.py](verify_heads.py) builds a small ONNX graph with two outputs of the same shapes as the detector. The graph uses opset 9 and IR 3 with initializers declared as inputs for the old parser. A 32 × 32 red patch covers one coarse and four fine cells. For the first anchor the objectness logit is `12 × mean_red − 6`, so the five covered cells yield +6 and all other cells yield −6. The script checks the entire CPU output against this construction before launching any C++ executable.

## Build the C++ programs

[build_samples.sh](build_samples.sh) builds both original entry points as headless Linux programs. Run one version at a time in its own SDK environment. Use a C++17 compiler, OpenCV 4 headers and libraries, the CUDA runtime, and the matching TensorRT headers, core library and ONNX parser. Set the following paths if they differ from the script defaults. Include any additional runtime dependencies on your library search path.

```sh
export CUDA_HOME=/usr/local/cuda
export TENSORRT_INCLUDE=/usr/include/x86_64-linux-gnu
export TENSORRT_LIB=/usr/lib/x86_64-linux-gnu
export OPENCV_INCLUDE=/usr/include/opencv4
export OPENCV_LIB=/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$TENSORRT_LIB:$OPENCV_LIB:$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
bash tests/build_samples.sh 10 build
python tests/verify_heads.py --trt-version 10 \
    --fp32 build/sample10-fp32 --int8 build/sample10-int8
```

For TensorRT 6 also supply [samples/common from the matching release](https://github.com/NVIDIA/TensorRT/tree/fba22ffadc523b3ca07fa593ae83273d87be734a/samples/common), including `logger.cpp`, and the parser runtime library.

```sh
# After switching to a TensorRT 6 and compatible CUDA installation
export TRT_SAMPLE_COMMON=/path/to/TensorRT/samples/common
bash tests/build_samples.sh 6 build
python tests/verify_heads.py --trt-version 6 --fp32 build/sample6-fp32
python tests/verify_heads.py --trt-version 6 --int8 build/sample6-int8
```

On a system where TensorRT 6 reports no fast INT8, the last command fails. Verify that specific refusal separately with `python tests/verify_heads.py --trt-version 6 --int8 build/sample6-int8 --expect-unsupported-int8`. The test requires an explicit diagnostic, exit code 1 and no engine, calibration table or output file.

## What a successful GPU run checks

- Build a fresh engine in a temporary directory. Compare 45,630 raw logits against the CPU reference with absolute tolerances of 1e-5 (FP32) and 0.2 (INT8). Check all five printed boxes and scores after decoding.
- Hide the ONNX file, invoke the program again and check that the saved engine hash and the raw output are unchanged.
- For INT8, remove the engine and image list, rebuild from the cached calibration table and recheck the outputs.
- In a fresh directory, supply a valid first calibration image and a missing second image. Require failure without retaining a partial plan, calibration table or output.

The [TensorRT 10 implementation](../sample_trt10.h) uses the [named tensor API](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-8x-to-10x-c-api.html). It retains [implicit INT8 calibration](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html) for this unquantized ONNX example. NVIDIA has deprecated this interface. These instructions cover the tested releases only.

## GPU observations on 2026-12-12

The tests used one NVIDIA B200, driver 580.173.02, Linux x86-64, GCC 11.4 and OpenCV 4.5.4. Both C++ files compiled and linked against each SDK.

- TensorRT 10.13.3.9 (NVIDIA's CUDA 12.9 packages, CUDA 12.8 toolkit on the host) ran both programs. The controlled model used four generated calibration images. Maximum absolute error was 0 for FP32 and 0 for INT8, including cached runs and the INT8 calibration-table rebuild. Both emitted five expected boxes, both replays were bitwise identical, and the missing second image left no output or caches. The inspector showed Float for FP32 and both Float and Int8 for INT8. TensorRT also warned that it ignored Int8 precision on some dequantization layers.
- TensorRT 6.0.1 with CUDA 10.2 and cuDNN 7.6.5.32 parsed the synthetic ONNX graph. The first FP32 build exceeded the test's 600-second timeout. A separate run reached the builder's `trtSmToCask` check and returned `Unsupported SM`. The INT8 capability query `platformHasFastInt8()` returned false. The dedicated negative check verified exit code 1 and no artifacts. Neither TensorRT 6 program completed inference on the B200. Use a GPU supported by that SDK to test the legacy inference paths.

### A second check with pretrained convolutions

The exact values in the controlled graph are easy to represent. For a more demanding test we used the [public Darknet weights](https://pjreddie.com/media/files/yolov3-tiny.weights) and [configuration](https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-tiny.cfg). The experiment retained the backbone, route, upsampling and head convolutions. Each final convolution kept the first 18 channels of each 85-channel anchor, including coordinates, objectness and the first 13 COCO class scores. This changes the task. The historical 13-class checkpoint, evaluation labels and calibration images were unavailable.

1. The source weights had SHA-256 `dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c`. Slice the final weights and biases with `np.arange(255).reshape(3, 85)[:, :18].ravel()` along the output-channel axis. The resulting ONNX graph used opset 9 and IR 4.
2. For [1.jpg](../1.jpg), [2.jpg](../2.jpg) and [3.jpg](../3.jpg), use tensors from the sample's C++ `prepareImage` for both CPU references. Compare ONNX Runtime CPU against the same channels in OpenCV DNN's full Darknet `conv_15` and `conv_22` outputs. Maximum relative L2 error across six comparisons was 2.49e-6 or less.
3. For TensorRT 10 MinMax calibration, use the 128 JPEGs from [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip). All 131 image files had distinct SHA-256 digests. For inference use only the three repository images.
4. Split each raw float32 dump after `54 × 13 × 13 = 9,126` values. For each head compute `norm(actual - reference) / norm(reference)` against ONNX Runtime CPU, before sigmoid, box decoding or suppression.

| Input | FP32 13 × 13 | FP32 26 × 26 | INT8 13 × 13 | INT8 26 × 26 |
| --- | ---: | ---: | ---: | ---: |
| 1.jpg | 1.012e-6 | 1.068e-6 | 0.08866 | 0.08075 |
| 2.jpg | 7.353e-7 | 7.596e-7 | 0.05282 | 0.06022 |
| 3.jpg | 7.235e-7 | 7.095e-7 | 0.04808 | 0.05383 |

The lowest INT8 cosine similarity was 0.99641. The inspector reported 18 Int8 and 5 Float output tensors in this plan. The maximum relative L2 error with an earlier EntropyCalibrator2 build on the same calibration inputs was about 0.1685. This comparison motivated the MinMax choice for this example. Calibration choice must be evaluated again on the target model and representative data.

Both programs reproduced the default image byte-for-byte from the saved engine with the model and calibration table removed. An INT8 rebuild from the table without the image list reproduced all three raw outputs. Both programs rejected a missing image, extra arguments and a corrupt engine. The pretrained experiment was run separately from the synthetic test script. The measurements cover these inputs only. They do not establish throughput or mAP.
