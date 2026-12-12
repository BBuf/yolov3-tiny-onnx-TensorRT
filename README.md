# YOLOv3-tiny inference with TensorRT 6 and 10

This C++ example takes a 416 × 416 RGB image and decodes two 13-class YOLOv3-tiny heads. The original checkpoint and calibration images are absent. You can still [run both programs on known inputs and check every output](tests/README.md).

On an NVIDIA B200, use [TensorRT 10.13.3](tests/README.md#gpu-observations-on-2026-12-12). Both programs ran on that combination. TensorRT 6.0.1 rejected the B200 during FP32 engine construction and reported no fast INT8 support.

| Source | TensorRT 6 | TensorRT 10 |
| --- | --- | --- |
| [FP32](yolov3-tiny-trt-fp32.cpp) | Implicit batch, FP16 and INT8 disabled | Explicit batch, TF32 and FP16 disabled |
| [INT8](yolov3-tiny-trt-int8.cpp) | Entropy calibration, requires `platformHasFastInt8()` | MinMax calibration, inspect actual layer formats |
| Execution | Binding indices and `execute` | [Named tensors and `enqueueV3`](sample_trt10.h) |

Both programs check that the input and outputs have a linear float layout. The output order is `[1, 54, 13, 13]` followed by `[1, 54, 26, 26]`. TensorRT 6 omits the leading batch dimension. Each cell uses three anchors with four box values, one objectness value and 13 class logits each. A stock 80-class COCO detector has 255 channels per head and cannot be passed directly to this decoder.

## Run your own model

[Build the two programs](tests/README.md#build-the-c-programs) against a matching TensorRT, CUDA and OpenCV installation. In a clean working directory, place your trusted `yolov3-tiny.onnx` and pass an image path to either program. Both default to [1.jpg](1.jpg). For INT8, supply `calibaration.txt` with one image path per line, using the spelling of the [old list](calibaration.txt). Relative paths are resolved from the working directory.

```sh
# Example with the TensorRT 10 executables and a prepared working directory
/path/to/sample10-fp32 1.jpg
TINY_SAMPLE_DUMP=int8.bin /path/to/sample10-int8 1.jpg
```

`TINY_SAMPLE_DUMP` writes 45,630 float32 values before box decoding, in head order. The TensorRT 10 path also writes inspector data to `<dump>.json` when available. Use these files to compare runs and check which layers use lower precision.

| Runtime | FP32 plan suffix | INT8 plan suffix | Calibration table suffix |
| --- | --- | --- | --- |
| 6 | `.fp32.trt` | `.int8.trt` | `.int8.calib.table` |
| 10 | `.trt10.fp32.trt` | `.trt10.minmax.int8.trt` | `.trt10.minmax.int8.calib.table` |

The suffixes are appended to `yolov3-tiny.onnx`. Both programs load an existing plan first. Use a fresh directory whenever the model, calibration data, GPU or runtime changes. These filenames separate modes and runtime families but do not hash file contents. Only load plans from a trusted source.

## Historical result

The previous FP32 sample enabled FP16 and both programs looked for the same
serialized engine. The sample loops also timed different numbers of executions.
Treat the published precision labels and timings as historical. The actual
engine used for each measurement cannot be recovered from the filenames.

The [original measurements and conversion notes](https://github.com/BBuf/yolov3-tiny-onnx-TensorRT/blob/e571d8aa3056c8eba51db09ec3ef7ab76860b55d/README.md) report 42 ms (FP32) and 10 ms (INT8) on a GTX 1050 Ti, with 95.0% mAP@50 for each on the original task. The guide also records the older Python/ONNX conversion setup and credits the [upstream YOLOv3-tiny deployment example](https://github.com/zombie0117/yolov3-tiny-onnx-TensorRT). These figures describe that historical machine, model and dataset.
