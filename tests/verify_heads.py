"""Verify the two C++ programs with synthetic 13-class heads, never detector weights."""
import argparse
import hashlib
import json
import re
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

MODEL = "yolov3-tiny.onnx"
SIDES = (13, 26)


def make_model():
    # The red channel is averaged over 16x16 or 32x32 cells. The two 1x1
    # convolutions give one high objectness logit per bright cell, anchor 0.
    nodes, constants, outputs = [], [], []
    nodes.append(helper.make_node("AveragePool", ["image"], ["grid"],
                                   kernel_shape=[16, 16], strides=[16, 16]))
    stem = np.zeros((32, 3, 1, 1), dtype=np.float32)
    stem[:, 0] = 1.0
    constants.append(numpy_helper.from_array(stem, "stem_weights"))
    nodes.append(helper.make_node("Conv", ["grid", "stem_weights"], ["stem"],
                                   kernel_shape=[1, 1]))
    nodes.append(helper.make_node("Relu", ["stem"], ["fine"]))
    nodes.append(helper.make_node("AveragePool", ["fine"], ["coarse"],
                                   kernel_shape=[2, 2], strides=[2, 2]))
    for side, name in zip(SIDES, ("coarse", "fine")):
        weight = np.zeros((54, 32, 1, 1), dtype=np.float32)
        weight[4] = 12 / 32
        bias = np.full(54, -6, dtype=np.float32)
        bias[:4] = 0
        bias[5] = 4
        out = "head_" + str(side)
        constants.extend((numpy_helper.from_array(weight, name + "_w"),
                          numpy_helper.from_array(bias, name + "_b")))
        nodes.append(helper.make_node("Conv", [name, name + "_w", name + "_b"], [out],
                                      kernel_shape=[1, 1]))
        outputs.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 54, side, side]))
    inputs = [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 416, 416])]
    # ONNX IR v3 requires every initializer among graph inputs. The old
    # TensorRT 6 parser looks those values up by name before importing Conv.
    inputs.extend(helper.make_tensor_value_info(w.name, w.data_type, list(w.dims))
                  for w in constants)
    graph = helper.make_graph(nodes, "synthetic_heads", inputs, outputs, constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)], ir_version=3)
    onnx.checker.check_model(model)
    return model


def prepare(folder):
    path = folder / MODEL
    onnx.save(make_model(), str(path))
    names = []
    for i, intensity in enumerate((255, 128, 192, 64)):
        rgb = np.zeros((416, 416, 3), dtype=np.uint8)
        rgb[128:160, 128:160, 0] = intensity
        name = f"patch-{i}.ppm"
        (folder / name).write_bytes(b"P6\n416 416\n255\n" + rgb.tobytes())
        names.append(name)
    (folder / "calibaration.txt").write_text("\n".join(names) + "\n")
    image = np.zeros((1, 3, 416, 416), dtype=np.float32)
    image[0, 0, 128:160, 128:160] = 1
    ref = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    results = ref.run(None, {"image": image})
    for side, array in zip(SIDES, results):
        assert array.shape == (1, 54, side, side)
        expected = np.full_like(array, -6)
        expected[:, :4] = 0
        expected[:, 5] = 4
        lo = 128 // (416 // side)
        hi = 160 // (416 // side)
        expected[:, 4, lo:hi, lo:hi] = 6
        np.testing.assert_array_equal(array, expected)
    flat = np.concatenate([a.ravel() for a in results])
    print("Synthetic fixture, ONNX Runtime CPU reference:", flat.size, "logits", flush=True)
    return flat


def invoke(folder, exe, mode, phase, ref):
    dump = folder / (mode + "-" + phase + ".bin")
    log = subprocess.run([str(exe), "patch-0.ppm"], cwd=folder,
                         env=dict(os.environ, TINY_SAMPLE_DUMP=str(dump)),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    print(mode, phase, "exit", log.returncode, flush=True)
    print(log.stdout[-1800:], flush=True)
    log.check_returncode()
    marker = {"build": "start building engine", "reload": "loading filename from:",
              "cache-rebuild": "Loaded calibration cache"}[phase]
    if marker not in log.stdout:
        raise AssertionError("Missing path marker " + marker)
    # Compare the five final detections as well as the raw head tensors.
    rows = sorted([float(x) for x in line.split(", ")]
                  for line in log.stdout.splitlines()
                  if re.fullmatch(r"[-+0-9.eE]+(?:, [-+0-9.eE]+){4}", line))
    expected = [[103.5, 103, 81, 82], [131, 129, 10, 14], [131, 145, 10, 14],
                [147, 129, 10, 14], [147, 145, 10, 14]]
    assert len(rows) == 5, rows
    np.testing.assert_allclose(sorted(row[1:] for row in rows), expected, rtol=0, atol=0.01)
    np.testing.assert_allclose([row[0] for row in rows], 0.979586, atol=0.005)
    actual = np.fromfile(dump, dtype=np.float32)
    np.testing.assert_allclose(actual, ref, rtol=0, atol=0.2 if mode == "int8" else 1e-5)
    assert np.isfinite(actual).all()
    print(mode, phase, "max abs error", np.max(np.abs(actual - ref)), flush=True)
    return actual


def bad_calibration(folder, exe, prefix):
    case = folder / "bad-calibration"
    case.mkdir()
    (case / MODEL).write_bytes((folder / MODEL).read_bytes())
    (case / "calibaration.txt").write_text("../patch-0.ppm\nmissing.ppm\n")
    result = subprocess.run([str(exe), "../patch-0.ppm"], cwd=case, text=True,
                            env=dict(os.environ, TINY_SAMPLE_DUMP="unexpected.bin"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    assert result.returncode == 1 and "Cannot decode calibration image" in result.stdout, result.stdout
    assert not (case / (prefix + ".int8.trt")).exists()
    assert not (case / (prefix + ".int8.calib.table")).exists()
    assert not (case / "unexpected.bin").exists()
    print("Rejected a missing second image without persisting an engine or table", flush=True)


def check_programs(folder, fp32, int8, ref, version):
    for mode, exe in (("fp32", fp32), ("int8", int8)):
        if not exe:
            continue
        exe = exe.resolve()
        prefix = MODEL
        if version == 10:
            prefix += ".trt10.minmax" if mode == "int8" else ".trt10"
        engine = folder / (prefix + "." + mode + ".trt")
        first = invoke(folder, exe, mode, "build", ref)
        if version == 10:
            profile = json.loads((folder / (mode + "-build.bin.json")).read_text())
            formats = {io.get("Format/Datatype", "") for layer in profile["Layers"]
                       for key in ("Inputs", "Outputs") for io in layer.get(key, [])}
            print(mode, "inspector formats", sorted(formats), flush=True)
        assert engine.stat().st_size > 0
        digest = hashlib.sha256(engine.read_bytes()).hexdigest()
        original = folder / MODEL
        saved = original.rename(folder / "hidden.onnx")
        replay = invoke(folder, exe, mode, "reload", ref)
        saved.rename(original)
        np.testing.assert_array_equal(first, replay)
        assert hashlib.sha256(engine.read_bytes()).hexdigest() == digest
        print(mode, "same engine and bitwise-identical replay", flush=True)
        if mode == "int8":
            table = folder / (prefix + ".int8.calib.table")
            assert table.stat().st_size > 0
            engine.unlink()
            (folder / "calibaration.txt").unlink()
            invoke(folder, exe, mode, "cache-rebuild", ref)
            bad_calibration(folder, exe, prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trt-version", type=int, choices=(6, 10), default=6)
    parser.add_argument("--fp32", type=Path)
    parser.add_argument("--int8", type=Path)
    parser.add_argument("--expect-unsupported-int8", action="store_true",
                        help="require the TensorRT 6 fast INT8 capability check to fail")
    args = parser.parse_args()
    if args.expect_unsupported_int8 and (args.trt_version != 6 or not args.int8):
        parser.error("--expect-unsupported-int8 requires --trt-version 6 and --int8")
    with tempfile.TemporaryDirectory(prefix="tiny-heads-") as tmp:
        folder = Path(tmp)
        ref = prepare(folder)
        if args.expect_unsupported_int8:
            result = subprocess.run([str(args.int8.resolve()), "patch-0.ppm"], cwd=folder,
                                    env=dict(os.environ, TINY_SAMPLE_DUMP="unexpected.bin"),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=600, text=True)
            print(result.stdout, flush=True)
            assert result.returncode == 1 and "platformHasFastInt8() returned false" in result.stdout
            assert not list(folder.glob("*.trt")) and not list(folder.glob("*.table"))
            assert not (folder / "unexpected.bin").exists()
            print("Verified the TensorRT 6 INT8 refusal, no INT8 inference", flush=True)
            args.int8 = None
        check_programs(folder, args.fp32, args.int8, ref, args.trt_version)


if __name__ == "__main__":
    main()
