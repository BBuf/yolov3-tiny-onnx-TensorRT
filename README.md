# YOLOv3-tiny inference with TensorRT 6

A historical C++ deployment example for a 13-class YOLOv3-tiny detector. Both paths use 416 × 416 inputs and OpenCV preprocessing.

| Path | What to inspect |
| --- | --- |
| [FP32 inference](yolov3-tiny-trt-fp32.cpp) | ONNX parsing, engine serialization, input preparation and box decoding |
| [INT8 inference and calibration](yolov3-tiny-trt-int8.cpp) | Entropy calibration from images, calibration cache and INT8 engine construction |

## Revisit the example

The recorded Windows setup used TensorRT 6.0, CUDA 9.0 and cuDNN 7.6. Supply the matching TensorRT sample headers and libraries, OpenCV, the detector ONNX file and a local image. The sample programs have hard-coded Windows paths for the model, engine and test images. Set separate engine filenames when comparing precisions so an existing serialized engine can be identified unambiguously.

For INT8, replace each line in [the calibration image list](calibaration.txt) with a real local image path and update the calibration-cache location in the source. The file in the repository is a path list. The calibration dataset must be supplied separately. [1.jpg](1.jpg), [2.jpg](2.jpg) and [3.jpg](3.jpg) are sample input images.

## Historical result

The [original measurements and conversion notes](https://github.com/BBuf/yolov3-tiny-onnx-TensorRT/blob/e571d8aa3056c8eba51db09ec3ef7ab76860b55d/README.md) report 42 ms (FP32) and 10 ms (INT8) on a GTX 1050 Ti, with 95.0% mAP@50 for each on the original task. The guide also records the older Python/ONNX conversion setup and credits the [upstream YOLOv3-tiny deployment example](https://github.com/zombie0117/yolov3-tiny-onnx-TensorRT). These figures describe that historical machine, model and dataset.
