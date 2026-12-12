#include <algorithm>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#ifndef TINY_SAMPLE_NO_GUI
#include <opencv2/highgui.hpp>
#endif
#include <assert.h>
#include <cmath>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#include <time.h>

#include "NvInfer.h"
#include "NvOnnxParser.h"
#if NV_TENSORRT_MAJOR == 6
#include "NvOnnxParserRuntime.h"
#include "argsParser.h"
#include "logger.h"
#include "common.h"
#elif NV_TENSORRT_MAJOR == 10
#include "sample_trt10.h"
#define CHECK(call) tiny_sample::check_cuda(call)
#else
#error "This sample supports TensorRT 6 or 10."
#endif
#include "sample_config.h"
#include "sample_io.h"

using namespace std;
using namespace nvinfer1;
using namespace nvonnxparser;
using namespace cv;
#include "NvInfer.h"
#include <vector>
#include <string>

// origin params
#if NV_TENSORRT_MAJOR == 6
samplesCommon::Args gArgs;
#endif

// Res params
string onnxFile = "yolov3-tiny.onnx";
const auto sampleMode = tiny_sample::Mode::int8;
const string engineFile = tiny_sample::engine_path(onnxFile, sampleMode);
string calibFile = "calibaration.txt";

vector<string> labels = { "abnormal" };
const int Classes = 13;
vector<vector<int> > output_shape = { { 1, 15 + 3 * Classes , 13, 13 },{ 1, 15 + 3 * Classes, 26, 26 } };
vector<vector<int> > g_masks = { { 3, 4, 5 },{ 0, 1, 2 } };
vector<vector<int> > g_anchors = { { 10, 14 },{ 23, 27 },{ 37, 58 },{ 81, 82 },{ 135, 169 },{ 344, 319 } };
float obj_threshold = 0.10;
float nms_threshold = 0.45;

int CATEGORY = 1;
int BATCH_SIZE = 1;
int INPUT_CHANNEL = 3;
int DETECT_WIDTH = 416;
int DETECT_HEIGHT = 416;

// 准备输入图片，返回预处理后的Vector
vector<float> prepareImage(cv::Mat& img) {
	int c = 3;
	int h = DETECT_WIDTH;   //net h
	int w = DETECT_WIDTH;   //net w

	float scale = min(float(w) / img.cols, float(h) / img.rows);
	auto scaleSize = cv::Size(img.cols * scale, img.rows * scale);

	cv::Mat rgb;
	cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
	cv::Mat resized;
	cv::resize(rgb, resized, scaleSize, 0, 0, INTER_CUBIC);

	cv::Mat cropped(h, w, CV_8UC3, 127);
	Rect rect((w - scaleSize.width) / 2, (h - scaleSize.height) / 2, scaleSize.width, scaleSize.height);
	resized.copyTo(cropped(rect));

	cv::Mat img_float;
	cropped.convertTo(img_float, CV_32FC3, 1.f / 255.0);


	//HWC TO CHW
	vector<Mat> input_channels(c);
	cv::split(img_float, input_channels);

	vector<float> result(h * w * c);
	auto data = result.data();
	int channelLength = h * w;
	for (int i = 0; i < c; ++i) {
		memcpy(data, input_channels[i].data, channelLength * sizeof(float));
		data += channelLength;
	}
	return result;
}

namespace nvinfer1 {
#if NV_TENSORRT_MAJOR == 10
    // Calibrate before layer fusion on the modern path.
    using SampleCalibrationBase = IInt8MinMaxCalibrator;
#else
    using SampleCalibrationBase = IInt8EntropyCalibrator;
#endif
    class SampleInt8Calibrator : public SampleCalibrationBase {
	public:
		SampleInt8Calibrator(const int &bacthSize,
			const std::string &imgPath,
			const std::string &calibTablePath);

		virtual ~SampleInt8Calibrator();
		bool failed() const { return invalidBatch; }

		int getBatchSize() const noexcept override { return batchSize; }

		bool getBatch(void *bindings[], const char *names[], int nbBindings) noexcept override;

		const void *readCalibrationCache(std::size_t &length) noexcept override;

		void writeCalibrationCache(const void *ptr, std::size_t length) noexcept override;

	private:

		bool forwardFace;

		int batchSize;
		size_t inputCount;
		size_t imageIndex;

		std::string calibTablePath;
		std::vector<std::string> imgPaths;

		float *batchData{ nullptr };
		void  *deviceInput{ nullptr };



		bool invalidBatch = false;
		std::vector<char> calibrationCache;
	};

	SampleInt8Calibrator::SampleInt8Calibrator(const int &bacthSize, const std::string &imgPath,
		const std::string &calibTablePath) :batchSize(bacthSize), calibTablePath(calibTablePath), imageIndex(0), forwardFace(
			false) {
		int inputChannel = 3;
		int inputH = 416;
		int inputW = 416;
		inputCount = bacthSize*inputChannel*inputH*inputW;
		std::ifstream f(imgPath);
		if (f.is_open()) {
			std::string temp;
			while (std::getline(f, temp)) {
                if (!temp.empty() && temp.back() == '\r') temp.pop_back();
                if (!temp.empty()) imgPaths.push_back(temp);
            }
		}
		int len = imgPaths.size();
		for (int i = 0; i < len; i++) {
			cout << imgPaths[i] << endl;
		}
		batchData = new float[inputCount];
		CHECK(cudaMalloc(&deviceInput, inputCount * sizeof(float)));
	}

	SampleInt8Calibrator::~SampleInt8Calibrator() {
		cudaFree(deviceInput);
		if (batchData)
			delete[] batchData;
	}

	bool SampleInt8Calibrator::getBatch(void **bindings, const char **names, int nbBindings) noexcept try {
        if (nbBindings != 1 || batchSize != 1) {
            invalidBatch = true;
            return false;
        }
		cout << imageIndex << " " << batchSize << endl;
		cout << imgPaths.size() << endl;
		if (imgPaths.empty()) {
            std::cerr << "No calibration images and no usable cache" << std::endl;
            invalidBatch = true;
            return false;
        }
        if (imageIndex + batchSize > imgPaths.size())
			return false;
		// load batch
		float* ptr = batchData;
		for (size_t j = imageIndex; j < imageIndex + batchSize; ++j)
		{
			//cout << imgPaths[j] << endl;
			Mat img = cv::imread(imgPaths[j]);
			if (img.empty()) {
				invalidBatch = true;
				std::cerr << "Cannot decode calibration image " << imgPaths[j] << std::endl;
				return false;
			}
			vector<float>inputData = prepareImage(img);
			cout << inputData.size() << endl;
			cout << inputCount << endl;
			if ((int)(inputData.size()) != inputCount)
			{
				invalidBatch = true;
				std::cout << "Invalid calibration input size" << std::endl;
				return false;
			}
			assert(inputData.size() == inputCount);
			int len = (int)(inputData.size());
			memcpy(ptr, inputData.data(), len * sizeof(float));

			ptr += inputData.size();
			std::cout << "load image " << imgPaths[j] << "  " << (j + 1)*100. / imgPaths.size() << "%" << std::endl;
		}
		imageIndex += batchSize;
		if (cudaMemcpy(deviceInput, batchData, inputCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            invalidBatch = true;
            return false;
        }
		bindings[0] = deviceInput;
		return true;
    } catch (const std::exception& e) {
        invalidBatch = true;
        std::cerr << "Calibration error: " << e.what() << std::endl;
        return false;
    }
    const void* SampleInt8Calibrator::readCalibrationCache(std::size_t &length) noexcept
	{
		calibrationCache.clear();
		std::ifstream input(calibTablePath, std::ios::binary);
		input >> std::noskipws;
		if (input.good())
			std::copy(std::istream_iterator<char>(input), std::istream_iterator<char>(),
				std::back_inserter(calibrationCache));

		length = calibrationCache.size();
        if (length) cout << "Loaded calibration cache " << calibTablePath << endl;
		return length ? &calibrationCache[0] : nullptr;
	}

	void SampleInt8Calibrator::writeCalibrationCache(const void *cache, std::size_t length) noexcept
	{
		if (invalidBatch) return;
		std::ofstream output(calibTablePath, std::ios::binary);
        output.write(reinterpret_cast<const char*>(cache), length);
        output.close();
        if (!output) invalidBatch = true;
	}
}


// Res struct & function
typedef struct DetectionRes {
	float x, y, w, h, prob;
} DetectionRes;

float sigmoid(float in) {
	return 1.f / (1.f + exp(-in));
}
float exponential(float in) {
	return exp(in);
}

float* merge(float* out1, float* out2, int bsize_out1, int bsize_out2)
{
	float* out_total = new float[bsize_out1 + bsize_out2];

	for (int j = 0; j < bsize_out1; ++j)
	{
		int index = j;
		out_total[index] = out1[j];
	}

	for (int j = 0; j < bsize_out2; ++j)
	{
		int index = j + bsize_out1;
		out_total[index] = out2[j];
	}
	return out_total;
}

vector<string> split(const string& str, char delim)
{
	stringstream ss(str);
	string token;
	vector<string> container;
	while (getline(ss, token, delim))
	{
		container.push_back(token);
	}

	return container;
}


// 执行NMS
void DoNms(vector<DetectionRes>& detections, float nmsThresh) {
	auto iouCompute = [](float * lbox, float* rbox) {
		float interBox[] = {
			max(lbox[0], rbox[0]), //left
			min(lbox[0] + lbox[2], rbox[0] + rbox[2]), //right
			max(lbox[1], rbox[1]), //top
			min(lbox[1] + lbox[3], rbox[1] + rbox[3]), //bottom
		};

		if (interBox[2] >= interBox[3] || interBox[0] >= interBox[1])
			return 0.0f;

		float interBoxS = (interBox[1] - interBox[0] + 1) * (interBox[3] - interBox[2] + 1);
		return interBoxS / (lbox[2] * lbox[3] + rbox[2] * rbox[3] - interBoxS);
	};

	sort(detections.begin(), detections.end(), [=](const DetectionRes & left, const DetectionRes & right) {
		return left.prob > right.prob;
	});

	vector<DetectionRes> result;
	for (unsigned int m = 0; m < detections.size(); ++m) {
		result.push_back(detections[m]);
		for (unsigned int n = m + 1; n < detections.size(); ++n) {
			if (iouCompute((float *)(&detections[m]), (float *)(&detections[n])) > nmsThresh) {
				detections.erase(detections.begin() + n);
				--n;
			}
		}
	}
	detections = move(result);
}

//后处理
vector<DetectionRes> postProcess(cv::Mat& image, float * output) {
	vector<DetectionRes> detections;
	int total_size = 0;
	for (int i = 0; i < output_shape.size(); i++) {
		auto shape = output_shape[i];
		int size = 1;
		for (int j = 0; j < shape.size(); j++) {
			size *= shape[j];
		}
		total_size += size;
	}

	int offset = 0;
	float * transposed_output = new float[total_size];
	float * transposed_output_t = transposed_output;
	for (int i = 0; i < output_shape.size(); i++) {
		auto shape = output_shape[i];  // nchw
		int chw = shape[1] * shape[2] * shape[3];
		int hw = shape[2] * shape[3];
		for (int n = 0; n < shape[0]; n++) {
			int offset_n = offset + n * chw;
			for (int h = 0; h < shape[2]; h++) {
				for (int w = 0; w < shape[3]; w++) {
					int h_w = h * shape[3] + w;
					for (int c = 0; c < shape[1]; c++) {
						int offset_c = offset_n + hw * c + h_w;
						*transposed_output_t++ = output[offset_c];
					}
				}
			}
		}
		offset += shape[0] * chw;
	}
	vector<vector<int> > shapes;
	for (int i = 0; i < output_shape.size(); i++) {
		auto shape = output_shape[i];
		vector<int> tmp = { shape[2], shape[3], 3, 5 + Classes };
		shapes.push_back(tmp);
	}

	offset = 0;
	for (int i = 0; i < output_shape.size(); i++) {
		auto masks = g_masks[i];
		vector<vector<int> > anchors;
		for (auto mask : masks)
			anchors.push_back(g_anchors[mask]);
		auto shape = shapes[i];
		for (int h = 0; h < shape[0]; h++) {
			int offset_h = offset + h * shape[1] * shape[2] * shape[3];
			for (int w = 0; w < shape[1]; w++) {
				int offset_w = offset_h + w * shape[2] * shape[3];
				for (int c = 0; c < shape[2]; c++) {
					int offset_c = offset_w + c * shape[3];
					float * ptr = transposed_output + offset_c;
					//ptr[4] = sigmoid(ptr[4]);
					//ptr[5] = sigmoid(ptr[5]);
					float score = 0;
					for (int i = 5; i < 5 + Classes; i++) {
						score = max(score, sigmoid(ptr[4]) * sigmoid(ptr[i]));
					}

					if (score < obj_threshold)
						continue;
					ptr[0] = sigmoid(ptr[0]);
					ptr[1] = sigmoid(ptr[1]);
					ptr[2] = exponential(ptr[2]) * anchors[c][0];
					ptr[3] = exponential(ptr[3]) * anchors[c][1];

					ptr[0] += w;
					ptr[1] += h;
					ptr[0] /= shape[0];
					ptr[1] /= shape[1];
					ptr[2] /= DETECT_WIDTH;
					ptr[3] /= DETECT_WIDTH;
					ptr[0] -= ptr[2] / 2;
					ptr[1] -= ptr[3] / 2;

					DetectionRes det;;
					det.x = ptr[0];
					det.y = ptr[1];
					det.w = ptr[2];
					det.h = ptr[3];
					det.prob = score;
					detections.push_back(det);
				}
			}
		}
		offset += shape[0] * shape[1] * shape[2] * shape[3];
	}
	delete[]transposed_output;

	int h = DETECT_WIDTH;   //net h
	int w = DETECT_WIDTH;   //net w

							//scale bbox to img
	int width = image.cols;
	int height = image.rows;
	float scale = min(float(w) / width, float(h) / height);
	float scaleSize[] = { width * scale, height * scale };

	//correct box
	for (auto& bbox : detections) {
		bbox.x = (bbox.x * w - (w - scaleSize[0]) / 2.f) / scale;
		bbox.y = (bbox.y * h - (h - scaleSize[1]) / 2.f) / scale;
		bbox.w *= w;
		bbox.h *= h;
		bbox.w /= scale;
		bbox.h /= scale;
	}

	//nms
	float nmsThresh = nms_threshold;
	if (nmsThresh > 0)
		DoNms(detections, nmsThresh);

	return detections;
}


// 加载TensorRT引擎文件
#if NV_TENSORRT_MAJOR == 6
bool readTrtFile(const std::string& engineFile, //引擎文件的名字
	IHostMemory*& trtModelStream)  //TensorRT模型的输出Buffer
{
	fstream file;
	cout << "loading filename from:" << engineFile << endl;
	nvinfer1::IRuntime* trtRuntime;
	nvonnxparser::IPluginFactory* onnxPlugin = createPluginFactory(gLogger.getTRTLogger()); //
	file.open(engineFile, ios::binary | ios::in);
	if (!file) return false;
	file.seekg(0, ios::end);
	const std::streamoff length = file.tellg();
	if (length <= 0) return false;
	//cout << "length:" << length << endl;
	file.seekg(0, ios::beg);
	std::unique_ptr<char[]> data(new char[length]);
	if (!file.read(data.get(), length)) return false;
	file.close();
	cout << "load engine done" << endl;
	std::cout << "deserializing" << endl;
	trtRuntime = createInferRuntime(gLogger.getTRTLogger());
	if (!trtRuntime) return false;
	ICudaEngine* engine = trtRuntime->deserializeCudaEngine(data.get(), length, onnxPlugin);
	if (!engine) {
		trtRuntime->destroy();
		return false;
	}
	cout << "deserialize done" << endl;
	trtModelStream = engine->serialize();
	engine->destroy();
	onnxPlugin->destroy();
	trtRuntime->destroy();
	return trtModelStream != nullptr;
}


// ONNX模型转为TensorRT引擎
bool onnxToTRTModel(const std::string& modelFile, // onnx文件的名字
	const std::string& filename,  // TensorRT引擎的名字 
	IHostMemory*& trtModelStream) // output buffer for the TensorRT model
{
	// 创建builder
	IBuilder* builder = createInferBuilder(gLogger.getTRTLogger());
	if (!builder) return false;
	if (!builder->platformHasFastInt8()) {
		std::cerr << "TensorRT 6 platformHasFastInt8() returned false" << std::endl;
		builder->destroy();
		return false;
	}
	nvinfer1::INetworkDefinition* network = builder->createNetwork();

	// 解析ONNX模型
	auto parser = nvonnxparser::createParser(*network, gLogger.getTRTLogger());


	//可选的 - 取消下面的注释可以查看网络中每层的详细信息
	//config->setPrintLayerInfo(true);
	//parser->reportParsingInfo();

	//判断是否成功解析ONNX模型
	if (!parser->parseFromFile(modelFile.c_str(), static_cast<int>(gLogger.getReportableSeverity())))
	{
		gLogError << "Failure while parsing ONNX file" << std::endl;
		return false;
	}


	// 建立推理引擎
	builder->setMaxBatchSize(BATCH_SIZE);
	builder->setMaxWorkspaceSize(1 << 30);

	nvinfer1::SampleInt8Calibrator *calibrator = nullptr;
	if (calibFile.size()>0) calibrator = new nvinfer1::SampleInt8Calibrator(BATCH_SIZE, calibFile, onnxFile + ".int8.calib.table");


	std::cout << "setInt8Mode" << std::endl;
	tiny_sample::configure_precision(*builder, sampleMode);
	builder->setInt8Calibrator(calibrator);
	/*if (gArgs.runInInt8)
	{
	samplesCommon::setAllTensorScales(network, 127.0f, 127.0f);
	}*/
	//samplesCommon::setAllTensorScales(network, 1.0f, 1.0f);
	cout << "start building engine" << endl;
	ICudaEngine* engine = builder->buildCudaEngine(*network);
	cout << "build engine done" << endl;
    const bool invalidCalibration = calibrator && calibrator->failed();
    delete calibrator;
    if (invalidCalibration || !engine) {
        if (engine) engine->destroy();
        parser->destroy();
        network->destroy();
        builder->destroy();
        return false;
    }
	// 销毁模型解释器
	parser->destroy();

	// 序列化引擎
	trtModelStream = engine->serialize();

    // Persist exactly the plan we will execute.
    if (!trtModelStream) return false;
    std::ofstream file(filename, std::ios::binary);
    file.write(static_cast<const char*>(trtModelStream->data()), trtModelStream->size());
    file.close();
    if (!file) {
        std::cerr << "Could not write " << filename << std::endl;
        return false;
    }

	// 销毁所有相关的东西
	engine->destroy();
	network->destroy();
	builder->destroy();

	return true;
}

inline int64_t volume(const nvinfer1::Dims& d)
{
	return std::accumulate(d.d, d.d + d.nbDims, 1, std::multiplies<int64_t>());
}

inline unsigned int getElementSize(nvinfer1::DataType t)
{
	switch (t)
	{
	case nvinfer1::DataType::kINT32: return 4;
	case nvinfer1::DataType::kFLOAT: return 4;
	case nvinfer1::DataType::kHALF: return 2;
	case nvinfer1::DataType::kINT8: return 1;
	}
	throw std::runtime_error("Invalid DataType.");
	return 0;
}

//执行前向推理
void doInferenceFrieza(IHostMemory* trtModelStream, cv::Mat img)
{
	//get engine
	assert(trtModelStream != nullptr);
	IRuntime* runtime = createInferRuntime(gLogger);
	nvonnxparser::IPluginFactory* onnxPlugin = createPluginFactory(gLogger.getTRTLogger());
	assert(runtime != nullptr);
	if (gArgs.useDLACore >= 0)
	{
		runtime->setDLACore(gArgs.useDLACore);
	}
	ICudaEngine* engine = runtime->deserializeCudaEngine(trtModelStream->data(), trtModelStream->size(), onnxPlugin);

	// 创建推理引擎
	assert(engine != nullptr);
	trtModelStream->destroy();
	IExecutionContext* context = engine->createExecutionContext();
	assert(context != nullptr);

	//读取输入数据到缓冲区管理对象中
	if (!tiny_sample::matches_detector(*engine))
        throw std::runtime_error("Expected float CHW bindings: 3x416x416, 54x13x13, 54x26x26");
	void* buffers[3];
	std::vector<int64_t> bufferSize;
	int nbBindings = engine->getNbBindings();
	bufferSize.resize(nbBindings);

	for (int i = 0; i < nbBindings; ++i)
	{
		nvinfer1::Dims dims = engine->getBindingDimensions(i);
		nvinfer1::DataType dtype = engine->getBindingDataType(i);
		int64_t totalSize = volume(dims) * 1 * getElementSize(dtype);
		bufferSize[i] = totalSize;
		CHECK(cudaMalloc(&buffers[i], totalSize));
	}

	// 创建CUDA流以执行此推断
	cudaStream_t stream;
	CHECK(cudaStreamCreate(&stream));

	//define inputImgs inputData outputDetections ...
	//vector<float> inputData;
	//inputData.reserve(DETECT_HEIGHT*DETECT_WIDTH*INPUT_CHANNEL*BATCH_SIZE);
	vector<cv::Mat> inputImgs;
	vector<DetectionRes> outputs;
	int outSize1 = bufferSize[1] / sizeof(float);
	int outSize2 = bufferSize[2] / sizeof(float);
	float* out1 = new float[outSize1];
	float* out2 = new float[outSize2];

	int index = 1,
		batchCount = 0;

	inputImgs.push_back(img);
	auto t_start_pre = std::chrono::high_resolution_clock::now();
	vector<float> curInput = prepareImage(img);
	auto t_end_pre = std::chrono::high_resolution_clock::now();
	float total_pre = std::chrono::duration<float, std::milli>(t_end_pre - t_start_pre).count();
	std::cout << "prepare image take: " << total_pre << " ms." << endl;

	/*
	inputData.insert(inputData.end(), curInput.begin(), curInput.end());
	batchCount++;
	if (batchCount < BATCH_SIZE && i + 1 < fileNames.size())
	continue;
	*/

	// DMA the input to the GPU,  execute the batch asynchronously, and DMA it back:
	// 将数据从主机输入缓冲区异步复制到设备输入缓冲区
	CHECK(cudaMemcpyAsync(buffers[0], curInput.data(), bufferSize[0], cudaMemcpyHostToDevice, stream));
	CHECK(cudaStreamSynchronize(stream));

	// 执行推理

	auto t_start = std::chrono::high_resolution_clock::now();
	for (int i = 0; i < 20; i++) {
		if (!context->execute(BATCH_SIZE, buffers)) {
            throw std::runtime_error("TensorRT execution failed");
        }
	}
	auto t_end = std::chrono::high_resolution_clock::now();
	float total = std::chrono::duration<float, std::milli>(t_end - t_start).count();
	std::cout << "Inference take: " << total / 20.0 << " ms." << endl;

	CHECK(cudaMemcpyAsync(out1, buffers[1], bufferSize[1], cudaMemcpyDeviceToHost, stream));
	CHECK(cudaMemcpyAsync(out2, buffers[2], bufferSize[2], cudaMemcpyDeviceToHost, stream));
	CHECK(cudaStreamSynchronize(stream));

	std::unique_ptr<float[]> out(merge(out1, out2, outSize1, outSize2));
    delete[] out1;
    delete[] out2;
    const bool headless = tiny_sample::dump_heads(out.get(), outSize1 + outSize2);

	// postprocess
	auto t_start_post = std::chrono::high_resolution_clock::now();
	auto boxes = postProcess(img, out.get());
	auto t_end_post = std::chrono::high_resolution_clock::now();
	float total_post = std::chrono::duration<float, std::milli>(t_end_post - t_start_post).count();
	std::cout << "Postprocess take: " << total_post << " ms." << endl;

	//print boxes
	for (int i = 0; i < boxes.size(); ++i)
	{
		cout << boxes[i].prob << ", " << boxes[i].x << ", " << boxes[i].y << ", " << boxes[i].w << ", " << boxes[i].h << endl;
		int x = boxes[i].x,
			y = boxes[i].y,
			w = boxes[i].w,
			h = boxes[i].h;
		cv::Rect rect = { x, y, w, h };
		cv::rectangle(img, rect, cv::Scalar(255, 255, 0), 2);
	}

	cout << "\n" << endl;


	// release the stream and the buffers
	cudaStreamDestroy(stream);
	CHECK(cudaFree(buffers[0]));
	CHECK(cudaFree(buffers[1]));
	CHECK(cudaFree(buffers[2]));

	// destroy the engine
	context->destroy();
	engine->destroy();
	onnxPlugin->destroy();
	runtime->destroy();

	if (headless) return;
#ifndef TINY_SAMPLE_NO_GUI
	cv::imshow("result", img);
	waitKey(0);
#endif

}

#endif

int main(int argc, char** argv)
{
	if (argc > 2) {
		std::cerr << "Usage: " << argv[0] << " [image]" << std::endl;
		return 1;
	}
	const auto imagePath = tiny_sample::image_path(argc, argv);
	cv::Mat img = cv::imread(imagePath);
	if (img.empty()) {
		std::cerr << "Cannot decode image " << imagePath << std::endl;
		return 1;
	}
#if NV_TENSORRT_MAJOR == 10
    try {
        nvinfer1::SampleInt8Calibrator calibration(BATCH_SIZE, calibFile,
            tiny_sample::cache_prefix10(onnxFile, sampleMode) + ".int8.calib.table");
        auto raw = tiny_sample::execute10(onnxFile, sampleMode, prepareImage(img),
                                          &calibration, [&] { return calibration.failed(); });
        auto boxes = postProcess(img, raw.data());
        for (const auto& b : boxes)
            std::cout << b.prob << ", " << b.x << ", " << b.y << ", " << b.w << ", " << b.h << std::endl;
        tiny_sample::dump_heads(raw.data(), raw.size());
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
#else
    IHostMemory* trtModelStream{ nullptr };
	const bool cached = std::ifstream(engineFile, std::ios::binary).good();
	const bool ok = cached ? readTrtFile(engineFile, trtModelStream)
	                       : onnxToTRTModel(onnxFile, engineFile, trtModelStream);
	if (!ok || !trtModelStream) {
		std::cerr << "Failed to " << (cached ? "load " : "build ") << engineFile << std::endl;
		return 1;
	}
	try {
        doInferenceFrieza(trtModelStream, img);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
#endif
    return 0;
}
