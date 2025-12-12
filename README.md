# OpenVINO + OpenCV 모델 Inference

OpenCV의 DNN 모듈을 활용하여 OpenVINO 모델을 추론하는 완전한 예제 코드입니다.

## 📋 개요

이 프로젝트는 OpenCV 4.5.4 이상에서 지원하는 OpenVINO 백엔드를 사용하여 딥러닝 모델 추론을 수행하는 방법을 보여줍니다.

### 주요 기능

- ✅ OpenVINO IR 모델 로딩 및 추론
- ✅ 이미지 분류 (Image Classification)
- ✅ 객체 탐지 (Object Detection)
- ✅ 웹캠 실시간 추론
- ✅ Python 및 C++ 구현
- ✅ CPU, GPU, MYRIAD 디바이스 지원

## 📂 프로젝트 구조

```
.
├── openvino_opencv_inference.py    # Python 구현 (고급)
├── openvino_opencv_inference.cpp   # C++ 구현
├── simple_example.py               # Python 간단한 예제
├── CMakeLists.txt                  # C++ 빌드 설정
├── requirements.txt                # Python 의존성
├── example_usage.md                # 상세 사용법 가이드
└── README.md                       # 이 파일
```

## 🚀 빠른 시작

### 1. 필수 요구사항

- **Python 3.7+** 또는 **C++14 호환 컴파일러**
- **OpenCV 4.5.4+** (OpenVINO 백엔드 지원)
- **OpenVINO Toolkit** (Model Optimizer 사용)

### 2. 설치

#### Python
```bash
pip install -r requirements.txt
```

#### C++
```bash
mkdir build && cd build
cmake ..
make
```

### 3. 간단한 사용 예제

#### 이미지 분류 (Python)
```bash
python simple_example.py models/resnet50.xml models/resnet50.bin cat.jpg
```

#### 객체 탐지 (Python)
```bash
python simple_example.py models/ssd.xml models/ssd.bin street.jpg detection
```

#### 웹캠 실시간 추론 (Python)
```bash
python simple_example.py models/resnet50.xml models/resnet50.bin webcam
```

## 📖 상세 사용법

### Python 고급 예제

```python
from openvino_opencv_inference import ImageClassifier

# 모델 로드
classifier = ImageClassifier(
    model_xml='models/resnet50.xml',
    labels_path='imagenet_labels.txt',
    device='CPU'
)

# 예측 수행
results, image = classifier.predict('cat.jpg', top_k=5)

# 결과 출력
for idx, prob, label in results:
    print(f"{label}: {prob*100:.2f}%")
```

### C++ 예제

```bash
./build/openvino_opencv_inference models/resnet50.xml cat.jpg classification labels.txt
```

## 🎯 지원 모델 유형

1. **이미지 분류**: ResNet, MobileNet, EfficientNet, VGG
2. **객체 탐지**: SSD, YOLO, Faster R-CNN, RetinaNet
3. **얼굴 인식**: face-detection-retail, face-reidentification
4. **세그멘테이션**: DeepLabV3, FCN

## 🔧 OpenVINO 모델 준비

### TensorFlow 모델 변환
```bash
mo --input_model model.pb --output_dir ./models/
```

### PyTorch 모델 변환
```bash
# ONNX로 먼저 변환
mo --input_model model.onnx --output_dir ./models/
```

### 사전 학습된 모델 다운로드
```bash
omz_downloader --name resnet-50-tf
omz_downloader --name ssd_mobilenet_v2_coco
```

## ⚡ 성능 최적화

1. **디바이스 선택**
   - `CPU`: 기본 CPU 추론
   - `GPU`: OpenCL 가속 (Intel GPU)
   - `MYRIAD`: Intel Movidius NCS

2. **정밀도 최적화**
   - FP32: 최고 정확도
   - FP16: GPU에 최적화
   - INT8: 최고 속도

3. **배치 처리**: 여러 이미지를 동시에 처리

## 📚 추가 자료

자세한 사용법과 예제는 [`example_usage.md`](example_usage.md) 파일을 참조하세요.

### 참고 링크
- [OpenVINO 공식 문서](https://docs.openvino.ai/)
- [OpenCV DNN 모듈](https://docs.opencv.org/master/d2/d58/tutorial_table_of_content_dnn.html)
- [Model Optimizer 가이드](https://docs.openvino.ai/latest/openvino_docs_MO_DG_Deep_Learning_Model_Optimizer_DevGuide.html)

## 🐛 문제 해결

### OpenVINO 백엔드가 감지되지 않는 경우

```python
import cv2
print(cv2.getBuildInformation())
# "Inference Engine" 섹션 확인
```

### 모델 로딩 오류
- XML과 BIN 파일이 같은 디렉토리에 있는지 확인
- 파일 경로가 올바른지 확인
- OpenVINO IR 형식으로 올바르게 변환되었는지 확인

## 📄 라이선스

이 프로젝트는 교육 및 연구 목적으로 제공됩니다.

## 🤝 기여

버그 리포트 및 개선 제안은 언제나 환영합니다!
