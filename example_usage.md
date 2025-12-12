# OpenVINO + OpenCV 추론 예제 사용법

이 프로젝트는 OpenCV의 DNN 모듈을 사용하여 OpenVINO 모델을 추론하는 예제 코드를 제공합니다.

## 요구사항

### Python
- Python 3.7 이상
- OpenCV 4.5.4 이상 (OpenVINO 백엔드 지원)
- NumPy

### C++
- CMake 3.10 이상
- OpenCV 4.5.4 이상 (OpenVINO 백엔드 지원)
- C++14 호환 컴파일러

## 설치

### Python 패키지 설치
```bash
pip install -r requirements.txt
```

### C++ 빌드
```bash
mkdir build && cd build
cmake ..
make
```

## OpenVINO 모델 준비

OpenVINO Model Optimizer를 사용하여 모델을 변환해야 합니다.

### TensorFlow 모델 변환 예제
```bash
mo --input_model model.pb --output_dir ./models/
```

### PyTorch 모델 변환 예제
```bash
# 먼저 ONNX로 변환
mo --input_model model.onnx --output_dir ./models/
```

변환 후 `model.xml`과 `model.bin` 파일이 생성됩니다.

## 사용 예제

### Python - 이미지 분류

```bash
python openvino_opencv_inference.py \
    --model models/resnet50.xml \
    --image samples/cat.jpg \
    --task classification \
    --labels imagenet_labels.txt \
    --device CPU
```

### Python - 객체 탐지

```bash
python openvino_opencv_inference.py \
    --model models/ssd_mobilenet.xml \
    --image samples/street.jpg \
    --task detection \
    --labels coco_labels.txt \
    --device CPU \
    --output result.jpg
```

### C++ - 이미지 분류

```bash
./build/openvino_opencv_inference \
    models/resnet50.xml \
    samples/cat.jpg \
    classification \
    imagenet_labels.txt
```

### C++ - 객체 탐지

```bash
./build/openvino_opencv_inference \
    models/ssd_mobilenet.xml \
    samples/street.jpg \
    detection \
    coco_labels.txt
```

## Python 코드 내에서 사용하기

### 이미지 분류 예제

```python
from openvino_opencv_inference import ImageClassifier

# 모델 로드
classifier = ImageClassifier(
    model_xml='models/resnet50.xml',
    labels_path='imagenet_labels.txt',
    device='CPU'
)

# 예측 수행
results, image = classifier.predict('samples/cat.jpg', top_k=5)

# 결과 출력
for idx, prob, label in results:
    print(f"{label}: {prob:.4f}")
```

### 객체 탐지 예제

```python
from openvino_opencv_inference import ObjectDetector

# 모델 로드
detector = ObjectDetector(
    model_xml='models/ssd_mobilenet.xml',
    labels_path='coco_labels.txt',
    device='CPU',
    confidence_threshold=0.5
)

# 탐지 수행
detections, image = detector.detect('samples/street.jpg')

# 결과 시각화
result_image = detector.draw_detections(image, detections)

# 저장
import cv2
cv2.imwrite('result.jpg', result_image)
```

## 지원 디바이스

- **CPU**: 기본 CPU에서 추론
- **GPU**: OpenCL을 사용한 GPU 가속 (Intel GPU)
- **MYRIAD**: Intel Movidius Neural Compute Stick

## 성능 최적화 팁

1. **배치 처리**: 여러 이미지를 배치로 처리하면 성능이 향상됩니다.
2. **적절한 디바이스 선택**: GPU가 있다면 GPU 디바이스 사용을 고려하세요.
3. **모델 최적화**: Model Optimizer 사용 시 적절한 precision (FP16, INT8) 선택
4. **입력 크기 조정**: 작은 입력 크기는 더 빠른 추론 속도를 제공합니다.

## 주요 OpenVINO 모델 예제

### 사전 학습된 모델 다운로드

OpenVINO는 다양한 사전 학습된 모델을 제공합니다:

```bash
# Model Downloader 사용
omz_downloader --name resnet-50-tf
omz_downloader --name ssd_mobilenet_v2_coco
omz_downloader --name face-detection-retail-0004
```

### 인기 있는 모델들

1. **이미지 분류**
   - ResNet-50
   - MobileNet
   - EfficientNet
   - VGG-16

2. **객체 탐지**
   - SSD MobileNet
   - YOLO v3/v4
   - Faster R-CNN
   - RetinaNet

3. **얼굴 인식/탐지**
   - face-detection-retail-0004
   - face-reidentification-retail-0095

4. **시맨틱 세그멘테이션**
   - deeplabv3
   - FCN

## 문제 해결

### OpenVINO 백엔드가 감지되지 않는 경우

OpenCV가 OpenVINO 지원으로 빌드되었는지 확인:

```python
import cv2
print(cv2.getBuildInformation())
# "Inference Engine" 섹션 확인
```

### 모델 로딩 오류

- XML과 BIN 파일이 같은 디렉토리에 있는지 확인
- 파일 경로가 올바른지 확인
- 모델이 OpenVINO IR 형식으로 올바르게 변환되었는지 확인

## 참고 자료

- [OpenVINO 공식 문서](https://docs.openvino.ai/)
- [OpenCV DNN 모듈](https://docs.opencv.org/master/d2/d58/tutorial_table_of_content_dnn.html)
- [Model Optimizer 가이드](https://docs.openvino.ai/latest/openvino_docs_MO_DG_Deep_Learning_Model_Optimizer_DevGuide.html)
