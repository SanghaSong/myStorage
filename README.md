# OpenCV + OpenVINO 모델 Inference 예제

OpenCV의 DNN 모듈을 활용하여 OpenVINO 모델을 inference하는 방법을 설명합니다.

## 개요

OpenCV 4.x 버전부터 DNN 모듈이 OpenVINO(Inference Engine)를 백엔드로 지원합니다.
이를 통해 OpenVINO IR 형식(.xml, .bin)의 모델을 쉽게 로드하고 실행할 수 있습니다.

## 주요 기능

- **OpenVINO IR 모델 로드**: `cv2.dnn.readNetFromModelOptimizer()`
- **다양한 모델 형식 지원**: ONNX, Caffe, TensorFlow, Darknet 등
- **하드웨어 가속**: Intel CPU, GPU(OpenCL) 지원
- **배치 처리**: 여러 이미지 동시 처리

## 설치 요구사항

### Python
```bash
pip install opencv-python
# 또는 OpenVINO 지원이 포함된 버전
pip install opencv-python-headless
```

### C++
```bash
# Ubuntu
sudo apt-get install libopencv-dev

# OpenVINO 설치 (선택사항)
# https://docs.openvino.ai/latest/openvino_docs_install_guides_installing_openvino_linux.html
```

## 사용 방법

### 1. 모델 로드

#### OpenVINO IR 모델 (.xml + .bin)
```python
import cv2

# OpenVINO IR 모델 로드
net = cv2.dnn.readNetFromModelOptimizer("model.xml", "model.bin")

# 또는 readNet 사용
net = cv2.dnn.readNet("model.xml", "model.bin")
```

#### ONNX 모델
```python
net = cv2.dnn.readNetFromONNX("model.onnx")
```

### 2. 백엔드 및 타겟 설정

```python
# OpenVINO 백엔드 사용
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)

# 타겟 설정
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)        # CPU
net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)     # Intel GPU
net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL_FP16)  # Intel GPU FP16
```

### 3. Inference 수행

```python
import cv2
import numpy as np

# 이미지 로드
image = cv2.imread("image.jpg")

# 전처리 - blob 생성
blob = cv2.dnn.blobFromImage(
    image,
    scalefactor=1.0/255.0,  # 정규화
    size=(224, 224),         # 입력 크기
    mean=(0, 0, 0),          # 평균값 빼기
    swapRB=True,             # BGR -> RGB
    crop=False
)

# 입력 설정 및 추론
net.setInput(blob)
output = net.forward()

# 결과 처리
probs = output.flatten()
class_id = np.argmax(probs)
confidence = probs[class_id]
print(f"예측 클래스: {class_id}, 신뢰도: {confidence:.2f}")
```

### 4. 객체 탐지 예제

```python
# 객체 탐지 모델 로드
net = cv2.dnn.readNetFromModelOptimizer("yolo.xml", "yolo.bin")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# 이미지 전처리
blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True)

# 추론
net.setInput(blob)
outputs = net.forward(net.getUnconnectedOutLayersNames())

# NMS 적용
indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
```

### 5. 배치 처리

```python
# 여러 이미지 동시 처리
images = [cv2.imread(f"image_{i}.jpg") for i in range(4)]
batch_blob = cv2.dnn.blobFromImages(images, 1.0/255.0, (224, 224))

net.setInput(batch_blob)
batch_output = net.forward()
```

## 백엔드/타겟 옵션

| 백엔드 | 설명 |
|--------|------|
| `DNN_BACKEND_DEFAULT` | 기본 (OpenCV) |
| `DNN_BACKEND_INFERENCE_ENGINE` | OpenVINO |
| `DNN_BACKEND_OPENCV` | OpenCV DNN |
| `DNN_BACKEND_CUDA` | NVIDIA CUDA |

| 타겟 | 설명 |
|------|------|
| `DNN_TARGET_CPU` | CPU 실행 |
| `DNN_TARGET_OPENCL` | Intel GPU (OpenCL) |
| `DNN_TARGET_OPENCL_FP16` | Intel GPU FP16 정밀도 |
| `DNN_TARGET_CUDA` | NVIDIA GPU |
| `DNN_TARGET_CUDA_FP16` | NVIDIA GPU FP16 |

## 모델 변환

OpenVINO Model Optimizer를 사용하여 다른 형식의 모델을 IR 형식으로 변환:

```bash
# ONNX -> OpenVINO IR
mo --input_model model.onnx --output_dir ./output

# TensorFlow -> OpenVINO IR  
mo --saved_model_dir ./saved_model --output_dir ./output

# PyTorch (ONNX 경유)
# 1. PyTorch -> ONNX
torch.onnx.export(model, dummy_input, "model.onnx")
# 2. ONNX -> OpenVINO IR
mo --input_model model.onnx --output_dir ./output
```

## 파일 구조

```
.
├── README.md
├── openvino_opencv_inference.cpp   # C++ 예제
├── openvino_opencv_inference.py    # Python 예제
└── models/                         # 모델 파일 디렉토리
    ├── model.xml                   # 네트워크 구조
    └── model.bin                   # 가중치
```

## 빌드 (C++)

```bash
# CMakeLists.txt
cmake_minimum_required(VERSION 3.10)
project(openvino_inference)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(inference openvino_opencv_inference.cpp)
target_link_libraries(inference ${OpenCV_LIBS})
```

```bash
mkdir build && cd build
cmake ..
make
```

## 참고 자료

- [OpenCV DNN 모듈 문서](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html)
- [OpenVINO 공식 문서](https://docs.openvino.ai/)
- [OpenCV-OpenVINO 통합 가이드](https://docs.opencv.org/4.x/d6/d0f/group__dnn.html)
