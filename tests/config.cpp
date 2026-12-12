#include "../sample_config.h"

#include <cassert>
#include <fstream>

struct Recorder {
    int fp16 = -1;
    int int8 = -1;
    void setFp16Mode(bool value) { fp16 = value; }
    void setInt8Mode(bool value) { int8 = value; }
};

int main(int argc, char** argv) {
    using namespace tiny_sample;
    const std::string model = "yolov3-tiny.onnx";
    assert(engine_path(model, Mode::fp32) != engine_path(model, Mode::int8));
    assert(engine_path(model, Mode::int8) != engine_path("other.onnx", Mode::int8));
    Recorder builder;
    configure_precision(builder, Mode::fp32);
    assert(builder.fp16 == 0 && builder.int8 == 0);
    configure_precision(builder, Mode::int8);
    assert(builder.fp16 == 0 && builder.int8 == 1);
    const auto image = image_path(argc, argv);
    assert(image == (argc > 1 ? argv[1] : std::string("1.jpg")));
    assert(std::ifstream(image, std::ios::binary).good());
}
