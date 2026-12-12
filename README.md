# YOLOv3-tiny inference with TensorRT 6

A historical C++ deployment example for a 13-class YOLOv3-tiny detector. Both paths use 416 × 416 inputs and OpenCV preprocessing.

| Path | What to inspect |
| --- | --- |
| [FP32 inference](yolov3-tiny-trt-fp32.cpp) | ONNX parsing, engine serialization, input preparation and box decoding |
| [INT8 inference and calibration](yolov3-tiny-trt-int8.cpp) | Entropy calibration from images, calibration cache and INT8 engine construction |

## Revisit the example

The original setup used Windows, TensorRT 6.0, CUDA 9.0 and cuDNN 7.6.
Build the two programs separately with the matching TensorRT sample headers,
libraries and OpenCV. From the working directory, supply `yolov3-tiny.onnx`
and run either executable with an optional image path. Both default to
[1.jpg](1.jpg). Try [2.jpg](2.jpg) and [3.jpg](3.jpg) using the same image
for both programs.

| Program | Engine file | Builder settings |
| --- | --- | --- |
| FP32 | `yolov3-tiny.onnx.fp32.trt` | FP16 off, INT8 off |
| INT8 | `yolov3-tiny.onnx.int8.trt` | FP16 off, INT8 on |

For INT8, replace the entries in [calibaration.txt](calibaration.txt) with
paths to your calibration images. The dataset is separate. Calibration uses
`yolov3-tiny.onnx.int8.calib.table`. Use a fresh working directory when
changing the checkpoint, calibration data, GPU or runtime. The filenames
separate modes but cannot identify the contents of an ONNX file.

### Check the configuration without TensorRT

From the repository root, run these commands with a C++11 compiler.

```sh
c++ -std=c++11 tests/config.cpp -o /tmp/tiny-config
/tmp/tiny-config
/tmp/tiny-config 2.jpg
```

This exercises the shared filename selection, image paths and builder calls
using a recording stand-in. It does not build a TensorRT engine. Inspect the
actual layer precisions, use the same warmup and measured iteration count,
and compare detections on the same inputs before drawing conclusions.

## Historical result

The previous FP32 sample enabled FP16 and both programs looked for the same
serialized engine. The sample loops also timed different numbers of executions.
Treat the published precision labels and timings as historical. The actual
engine used for each measurement cannot be recovered from the filenames.

The [original measurements and conversion notes](https://github.com/BBuf/yolov3-tiny-onnx-TensorRT/blob/e571d8aa3056c8eba51db09ec3ef7ab76860b55d/README.md) report 42 ms (FP32) and 10 ms (INT8) on a GTX 1050 Ti, with 95.0% mAP@50 for each on the original task. The guide also records the older Python/ONNX conversion setup and credits the [upstream YOLOv3-tiny deployment example](https://github.com/zombie0117/yolov3-tiny-onnx-TensorRT). These figures describe that historical machine, model and dataset.
