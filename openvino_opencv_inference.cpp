/**
 * OpenVINO 모델을 OpenCV DNN 모듈을 사용하여 추론하는 C++ 예제
 * OpenCV 4.5.4 이상에서 OpenVINO 백엔드를 지원합니다.
 */

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

using namespace cv;
using namespace cv::dnn;
using namespace std;

/**
 * OpenVINO 모델 추론 클래스
 */
class OpenVINOInference {
protected:
    Net net;
    string modelXML;
    string modelBIN;
    string device;
    
public:
    /**
     * 생성자
     * @param xml OpenVINO IR 모델의 XML 파일 경로
     * @param bin OpenVINO IR 모델의 BIN 파일 경로
     * @param dev 추론 장치 ("CPU", "GPU", "MYRIAD" 등)
     */
    OpenVINOInference(const string& xml, const string& bin, const string& dev = "CPU") 
        : modelXML(xml), modelBIN(bin), device(dev) {
        loadModel();
    }
    
    /**
     * 모델 로드 및 백엔드 설정
     */
    void loadModel() {
        cout << "모델 로딩 중: " << modelXML << endl;
        
        // OpenCV DNN 모듈을 사용하여 OpenVINO 모델 로드
        net = readNetFromModelOptimizer(modelXML, modelBIN);
        
        // OpenVINO 백엔드 설정
        net.setPreferableBackend(DNN_BACKEND_INFERENCE_ENGINE);
        
        // 디바이스 설정
        if (device == "CPU") {
            net.setPreferableTarget(DNN_TARGET_CPU);
        } else if (device == "GPU") {
            net.setPreferableTarget(DNN_TARGET_OPENCL);
        } else if (device == "MYRIAD") {
            net.setPreferableTarget(DNN_TARGET_MYRIAD);
        } else {
            cout << "경고: 알 수 없는 디바이스 '" << device << "', CPU로 설정합니다." << endl;
            net.setPreferableTarget(DNN_TARGET_CPU);
        }
        
        cout << "모델 로딩 완료. 디바이스: " << device << endl;
    }
    
    /**
     * 이미지 전처리
     * @param image 입력 이미지 (BGR 형식)
     * @param inputSize 모델 입력 크기
     * @param mean 평균값 (R, G, B)
     * @param scale 스케일 팩터
     * @param swapRB RGB <-> BGR 변환 여부
     * @return 전처리된 blob
     */
    Mat preprocess(const Mat& image, const Size& inputSize = Size(224, 224),
                   const Scalar& mean = Scalar(0, 0, 0), double scale = 1.0,
                   bool swapRB = true) {
        Mat blob;
        blobFromImage(image, blob, scale, inputSize, mean, swapRB, false);
        return blob;
    }
    
    /**
     * 추론 실행
     * @param blob 전처리된 입력 데이터
     * @return 추론 결과
     */
    Mat infer(const Mat& blob) {
        // 입력 설정
        net.setInput(blob);
        
        // 추론 실행
        Mat output = net.forward();
        
        return output;
    }
    
    /**
     * 이미지 파일로부터 추론 실행
     * @param imagePath 이미지 파일 경로
     * @param inputSize 모델 입력 크기
     * @param mean 평균값
     * @param scale 스케일 팩터
     * @return pair<추론 결과, 원본 이미지>
     */
    pair<Mat, Mat> inferImage(const string& imagePath, 
                              const Size& inputSize = Size(224, 224),
                              const Scalar& mean = Scalar(0, 0, 0),
                              double scale = 1.0) {
        // 이미지 로드
        Mat image = imread(imagePath);
        if (image.empty()) {
            throw runtime_error("이미지를 로드할 수 없습니다: " + imagePath);
        }
        
        // 전처리
        Mat blob = preprocess(image, inputSize, mean, scale);
        
        // 추론
        Mat output = infer(blob);
        
        return make_pair(output, image);
    }
};

/**
 * 이미지 분류를 위한 클래스
 */
class ImageClassifier : public OpenVINOInference {
private:
    vector<string> labels;
    
public:
    ImageClassifier(const string& xml, const string& bin, 
                   const string& labelsPath = "", const string& dev = "CPU")
        : OpenVINOInference(xml, bin, dev) {
        if (!labelsPath.empty()) {
            loadLabels(labelsPath);
        }
    }
    
    /**
     * 라벨 파일 로드
     */
    void loadLabels(const string& labelsPath) {
        ifstream file(labelsPath);
        if (!file.is_open()) {
            throw runtime_error("라벨 파일을 열 수 없습니다: " + labelsPath);
        }
        
        string line;
        while (getline(file, line)) {
            labels.push_back(line);
        }
        file.close();
    }
    
    /**
     * 이미지 분류 예측
     * @param imagePath 이미지 파일 경로
     * @param topK 상위 k개 결과 반환
     * @return vector<tuple<인덱스, 확률, 라벨>>
     */
    vector<tuple<int, float, string>> predict(const string& imagePath, int topK = 5) {
        // 추론 실행
        auto result = inferImage(imagePath, Size(224, 224), Scalar(0, 0, 0), 1.0);
        Mat output = result.first;
        
        // 결과를 1D 벡터로 변환
        Mat flatOutput = output.reshape(1, 1);
        vector<float> probs(flatOutput.begin<float>(), flatOutput.end<float>());
        
        // 상위 k개 인덱스 찾기
        vector<int> indices(probs.size());
        iota(indices.begin(), indices.end(), 0);
        partial_sort(indices.begin(), indices.begin() + topK, indices.end(),
                    [&probs](int i, int j) { return probs[i] > probs[j]; });
        
        // 결과 생성
        vector<tuple<int, float, string>> results;
        for (int i = 0; i < topK && i < indices.size(); i++) {
            int idx = indices[i];
            string label = (labels.empty() || idx >= labels.size()) ? 
                          "Class " + to_string(idx) : labels[idx];
            results.push_back(make_tuple(idx, probs[idx], label));
        }
        
        return results;
    }
};

/**
 * 객체 탐지를 위한 클래스
 */
class ObjectDetector : public OpenVINOInference {
private:
    vector<string> labels;
    float confidenceThreshold;
    
public:
    struct Detection {
        int classId;
        string label;
        float confidence;
        Rect bbox;
    };
    
    ObjectDetector(const string& xml, const string& bin,
                  const string& labelsPath = "", const string& dev = "CPU",
                  float confThreshold = 0.5)
        : OpenVINOInference(xml, bin, dev), confidenceThreshold(confThreshold) {
        if (!labelsPath.empty()) {
            loadLabels(labelsPath);
        }
    }
    
    /**
     * 라벨 파일 로드
     */
    void loadLabels(const string& labelsPath) {
        ifstream file(labelsPath);
        if (!file.is_open()) {
            throw runtime_error("라벨 파일을 열 수 없습니다: " + labelsPath);
        }
        
        string line;
        while (getline(file, line)) {
            labels.push_back(line);
        }
        file.close();
    }
    
    /**
     * 객체 탐지 수행
     * @param imagePath 이미지 파일 경로
     * @param inputSize 모델 입력 크기
     * @return pair<탐지 결과 벡터, 원본 이미지>
     */
    pair<vector<Detection>, Mat> detect(const string& imagePath, 
                                        const Size& inputSize = Size(300, 300)) {
        // 추론 실행
        auto result = inferImage(imagePath, inputSize, Scalar(0, 0, 0), 1.0);
        Mat output = result.first;
        Mat image = result.second;
        
        // 결과 파싱 (SSD 스타일 출력 가정)
        // output shape: [1, 1, N, 7] where 7 = [image_id, label, conf, x_min, y_min, x_max, y_max]
        vector<Detection> detections;
        int h = image.rows;
        int w = image.cols;
        
        float* data = (float*)output.data;
        for (int i = 0; i < output.size[2]; i++) {
            float confidence = data[i * 7 + 2];
            if (confidence > confidenceThreshold) {
                int classId = (int)data[i * 7 + 1];
                int xMin = (int)(data[i * 7 + 3] * w);
                int yMin = (int)(data[i * 7 + 4] * h);
                int xMax = (int)(data[i * 7 + 5] * w);
                int yMax = (int)(data[i * 7 + 6] * h);
                
                string label = (labels.empty() || classId >= labels.size()) ?
                              "Class " + to_string(classId) : labels[classId];
                
                Detection det;
                det.classId = classId;
                det.label = label;
                det.confidence = confidence;
                det.bbox = Rect(xMin, yMin, xMax - xMin, yMax - yMin);
                
                detections.push_back(det);
            }
        }
        
        return make_pair(detections, image);
    }
    
    /**
     * 탐지 결과를 이미지에 그림
     */
    Mat drawDetections(const Mat& image, const vector<Detection>& detections) {
        Mat resultImage = image.clone();
        
        for (const auto& det : detections) {
            // 바운딩 박스 그리기
            rectangle(resultImage, det.bbox, Scalar(0, 255, 0), 2);
            
            // 라벨 텍스트
            string text = det.label + ": " + to_string(det.confidence).substr(0, 4);
            putText(resultImage, text, 
                   Point(det.bbox.x, det.bbox.y - 10),
                   FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 0), 2);
        }
        
        return resultImage;
    }
};

/**
 * 메인 함수
 */
int main(int argc, char** argv) {
    // 간단한 사용 예제
    if (argc < 4) {
        cout << "사용법: " << argv[0] << " <model.xml> <image.jpg> <task:classification|detection> [labels.txt]" << endl;
        return -1;
    }
    
    string modelXML = argv[1];
    string imagePath = argv[2];
    string task = argv[3];
    string labelsPath = (argc > 4) ? argv[4] : "";
    
    // BIN 파일 경로 자동 생성
    string modelBIN = modelXML.substr(0, modelXML.find_last_of('.')) + ".bin";
    
    try {
        if (task == "classification") {
            cout << "=== 이미지 분류 모드 ===" << endl;
            ImageClassifier classifier(modelXML, modelBIN, labelsPath, "CPU");
            auto results = classifier.predict(imagePath);
            
            cout << "\n예측 결과:" << endl;
            for (const auto& result : results) {
                int idx = get<0>(result);
                float prob = get<1>(result);
                string label = get<2>(result);
                cout << "  " << label << ": " << prob << " (" << (prob * 100) << "%)" << endl;
            }
            
        } else if (task == "detection") {
            cout << "=== 객체 탐지 모드 ===" << endl;
            ObjectDetector detector(modelXML, modelBIN, labelsPath, "CPU");
            auto result = detector.detect(imagePath);
            auto detections = result.first;
            auto image = result.second;
            
            cout << "\n탐지된 객체 수: " << detections.size() << endl;
            for (const auto& det : detections) {
                cout << "  " << det.label << ": " << det.confidence 
                     << " at (" << det.bbox.x << ", " << det.bbox.y 
                     << ", " << det.bbox.width << ", " << det.bbox.height << ")" << endl;
            }
            
            // 결과 시각화
            Mat resultImage = detector.drawDetections(image, detections);
            imwrite("output.jpg", resultImage);
            cout << "\n결과 이미지 저장됨: output.jpg" << endl;
            
        } else {
            cout << "오류: 알 수 없는 작업 유형 '" << task << "'" << endl;
            return -1;
        }
        
    } catch (const exception& e) {
        cerr << "오류 발생: " << e.what() << endl;
        return -1;
    }
    
    return 0;
}
