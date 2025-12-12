/**
 * OpenCV DNN 모듈을 활용한 OpenVINO 모델 Inference 예제
 * 
 * OpenCV의 DNN 모듈은 OpenVINO를 백엔드로 사용하여 
 * IR 모델(.xml, .bin)을 로드하고 inference를 수행할 수 있습니다.
 */

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <chrono>

// 이미지 분류 모델 Inference 클래스
class OpenVINOClassifier {
public:
    OpenVINOClassifier(const std::string& modelXml, const std::string& modelBin) {
        // OpenVINO IR 모델 로드 (xml: 네트워크 구조, bin: 가중치)
        net_ = cv::dnn::readNetFromModelOptimizer(modelXml, modelBin);
        
        if (net_.empty()) {
            throw std::runtime_error("모델 로드 실패: " + modelXml);
        }
        
        // OpenVINO 백엔드 및 타겟 설정
        // DNN_BACKEND_INFERENCE_ENGINE: OpenVINO 백엔드
        // DNN_TARGET_CPU: CPU에서 실행
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_INFERENCE_ENGINE);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        
        std::cout << "모델 로드 완료: " << modelXml << std::endl;
    }
    
    // GPU(Intel GPU)에서 실행하도록 설정
    void setTargetGPU() {
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_OPENCL);
    }
    
    // FP16 정밀도로 실행 (GPU에서 더 빠름)
    void setTargetGPUFP16() {
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_OPENCL_FP16);
    }
    
    // 이미지 분류 수행
    std::vector<float> classify(const cv::Mat& image, 
                                 const cv::Size& inputSize = cv::Size(224, 224),
                                 float scale = 1.0/255.0,
                                 const cv::Scalar& mean = cv::Scalar(0, 0, 0),
                                 bool swapRB = true) {
        // 이미지 전처리 - blob 생성
        cv::Mat blob = cv::dnn::blobFromImage(
            image,      // 입력 이미지
            scale,      // 스케일 팩터
            inputSize,  // 네트워크 입력 크기
            mean,       // 평균값 빼기
            swapRB,     // BGR -> RGB 변환
            false       // crop 여부
        );
        
        // 네트워크에 입력 설정
        net_.setInput(blob);
        
        // 추론 수행
        auto start = std::chrono::high_resolution_clock::now();
        cv::Mat output = net_.forward();
        auto end = std::chrono::high_resolution_clock::now();
        
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "Inference 시간: " << duration.count() << " ms" << std::endl;
        
        // 결과를 벡터로 변환
        std::vector<float> result(output.begin<float>(), output.end<float>());
        return result;
    }
    
    // Top-K 결과 반환
    std::vector<std::pair<int, float>> getTopK(const std::vector<float>& probs, int k = 5) {
        std::vector<std::pair<int, float>> indexProbs;
        for (size_t i = 0; i < probs.size(); ++i) {
            indexProbs.emplace_back(i, probs[i]);
        }
        
        // 확률 기준 내림차순 정렬
        std::partial_sort(indexProbs.begin(), indexProbs.begin() + k, indexProbs.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });
        
        indexProbs.resize(k);
        return indexProbs;
    }

private:
    cv::dnn::Net net_;
};


// 객체 탐지 모델 Inference 클래스 (YOLO, SSD 등)
class OpenVINODetector {
public:
    struct Detection {
        int classId;
        float confidence;
        cv::Rect box;
    };
    
    OpenVINODetector(const std::string& modelXml, const std::string& modelBin,
                     float confThreshold = 0.5, float nmsThreshold = 0.4)
        : confThreshold_(confThreshold), nmsThreshold_(nmsThreshold) {
        
        net_ = cv::dnn::readNetFromModelOptimizer(modelXml, modelBin);
        
        if (net_.empty()) {
            throw std::runtime_error("모델 로드 실패: " + modelXml);
        }
        
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_INFERENCE_ENGINE);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        
        // 출력 레이어 이름 가져오기
        outputNames_ = net_.getUnconnectedOutLayersNames();
        
        std::cout << "객체 탐지 모델 로드 완료" << std::endl;
    }
    
    // 객체 탐지 수행
    std::vector<Detection> detect(const cv::Mat& image,
                                   const cv::Size& inputSize = cv::Size(416, 416)) {
        cv::Mat blob = cv::dnn::blobFromImage(
            image, 1.0/255.0, inputSize, cv::Scalar(), true, false
        );
        
        net_.setInput(blob);
        
        std::vector<cv::Mat> outputs;
        net_.forward(outputs, outputNames_);
        
        return postProcess(image, outputs);
    }
    
    // 결과 시각화
    void drawDetections(cv::Mat& image, const std::vector<Detection>& detections,
                        const std::vector<std::string>& classNames = {}) {
        for (const auto& det : detections) {
            cv::rectangle(image, det.box, cv::Scalar(0, 255, 0), 2);
            
            std::string label = cv::format("%.2f", det.confidence);
            if (!classNames.empty() && det.classId < static_cast<int>(classNames.size())) {
                label = classNames[det.classId] + ": " + label;
            }
            
            int baseLine;
            cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            
            cv::rectangle(image, 
                cv::Point(det.box.x, det.box.y - labelSize.height - 10),
                cv::Point(det.box.x + labelSize.width, det.box.y),
                cv::Scalar(0, 255, 0), cv::FILLED);
            
            cv::putText(image, label, cv::Point(det.box.x, det.box.y - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        }
    }

private:
    cv::dnn::Net net_;
    std::vector<std::string> outputNames_;
    float confThreshold_;
    float nmsThreshold_;
    
    std::vector<Detection> postProcess(const cv::Mat& image, 
                                        const std::vector<cv::Mat>& outputs) {
        std::vector<int> classIds;
        std::vector<float> confidences;
        std::vector<cv::Rect> boxes;
        
        float xFactor = static_cast<float>(image.cols) / 416.0f;
        float yFactor = static_cast<float>(image.rows) / 416.0f;
        
        for (const auto& output : outputs) {
            const float* data = reinterpret_cast<const float*>(output.data);
            
            for (int i = 0; i < output.rows; ++i) {
                float confidence = data[4];
                
                if (confidence >= confThreshold_) {
                    cv::Mat scores = output.row(i).colRange(5, output.cols);
                    cv::Point classIdPoint;
                    double maxClassScore;
                    cv::minMaxLoc(scores, nullptr, &maxClassScore, nullptr, &classIdPoint);
                    
                    if (maxClassScore > confThreshold_) {
                        float cx = data[0] * xFactor;
                        float cy = data[1] * yFactor;
                        float w = data[2] * xFactor;
                        float h = data[3] * yFactor;
                        
                        int left = static_cast<int>(cx - w / 2);
                        int top = static_cast<int>(cy - h / 2);
                        
                        classIds.push_back(classIdPoint.x);
                        confidences.push_back(static_cast<float>(maxClassScore));
                        boxes.emplace_back(left, top, static_cast<int>(w), static_cast<int>(h));
                    }
                }
                data += output.cols;
            }
        }
        
        // Non-Maximum Suppression 적용
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confidences, confThreshold_, nmsThreshold_, indices);
        
        std::vector<Detection> detections;
        for (int idx : indices) {
            Detection det;
            det.classId = classIds[idx];
            det.confidence = confidences[idx];
            det.box = boxes[idx];
            detections.push_back(det);
        }
        
        return detections;
    }
};


// 일반적인 모델 로드 및 추론을 위한 유틸리티 함수들
namespace OpenVINOUtils {

    // 다양한 형식의 모델 로드 (ONNX, Caffe, TensorFlow 등도 지원)
    cv::dnn::Net loadModel(const std::string& modelPath, 
                           const std::string& configPath = "",
                           const std::string& framework = "") {
        cv::dnn::Net net;
        
        if (configPath.empty()) {
            net = cv::dnn::readNet(modelPath, "", framework);
        } else {
            net = cv::dnn::readNet(modelPath, configPath, framework);
        }
        
        // OpenVINO 백엔드 설정
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_INFERENCE_ENGINE);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        
        return net;
    }
    
    // 성능 측정
    void measurePerformance(cv::dnn::Net& net, const cv::Mat& blob, int iterations = 100) {
        // 워밍업
        for (int i = 0; i < 10; ++i) {
            net.setInput(blob);
            net.forward();
        }
        
        // 측정
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            net.setInput(blob);
            net.forward();
        }
        auto end = std::chrono::high_resolution_clock::now();
        
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        double avgTime = static_cast<double>(duration.count()) / iterations;
        
        std::cout << "평균 Inference 시간: " << avgTime << " ms" << std::endl;
        std::cout << "FPS: " << 1000.0 / avgTime << std::endl;
    }
    
    // 레이어 정보 출력
    void printLayerInfo(const cv::dnn::Net& net) {
        std::vector<std::string> layerNames = net.getLayerNames();
        std::cout << "총 레이어 수: " << layerNames.size() << std::endl;
        
        for (size_t i = 0; i < layerNames.size(); ++i) {
            std::cout << i << ": " << layerNames[i] << std::endl;
        }
    }
}


// 메인 함수 - 사용 예제
int main(int argc, char** argv) {
    try {
        // 예제 1: 이미지 분류
        std::cout << "=== 이미지 분류 예제 ===" << std::endl;
        
        // OpenVINO IR 모델 경로 (model optimizer로 변환된 모델)
        std::string classifierXml = "models/resnet50.xml";
        std::string classifierBin = "models/resnet50.bin";
        
        // 모델이 존재하는 경우에만 실행
        // OpenVINOClassifier classifier(classifierXml, classifierBin);
        
        // 이미지 로드
        // cv::Mat image = cv::imread("test_image.jpg");
        // if (image.empty()) {
        //     std::cerr << "이미지 로드 실패" << std::endl;
        //     return -1;
        // }
        
        // 분류 수행
        // auto probs = classifier.classify(image);
        // auto topK = classifier.getTopK(probs, 5);
        
        // std::cout << "Top-5 결과:" << std::endl;
        // for (const auto& [classId, prob] : topK) {
        //     std::cout << "  Class " << classId << ": " << prob * 100 << "%" << std::endl;
        // }
        
        
        // 예제 2: 객체 탐지
        std::cout << "\n=== 객체 탐지 예제 ===" << std::endl;
        
        std::string detectorXml = "models/yolov5.xml";
        std::string detectorBin = "models/yolov5.bin";
        
        // OpenVINODetector detector(detectorXml, detectorBin);
        // auto detections = detector.detect(image);
        // detector.drawDetections(image, detections);
        // cv::imwrite("detection_result.jpg", image);
        
        
        // 예제 3: ONNX 모델 직접 사용
        std::cout << "\n=== ONNX 모델 예제 ===" << std::endl;
        
        // cv::dnn::Net onnxNet = OpenVINOUtils::loadModel("models/model.onnx");
        // cv::Mat blob = cv::dnn::blobFromImage(image, 1.0/255.0, cv::Size(224, 224));
        // OpenVINOUtils::measurePerformance(onnxNet, blob);
        
        
        // 예제 4: 비동기 추론 (배치 처리)
        std::cout << "\n=== 배치 처리 예제 ===" << std::endl;
        
        // 여러 이미지를 하나의 배치로 처리
        // std::vector<cv::Mat> images = {image1, image2, image3, image4};
        // cv::Mat batchBlob = cv::dnn::blobFromImages(images, 1.0/255.0, cv::Size(224, 224));
        // net.setInput(batchBlob);
        // cv::Mat batchOutput = net.forward();
        
        std::cout << "\n모든 예제 완료!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "에러: " << e.what() << std::endl;
        return -1;
    }
    
    return 0;
}
