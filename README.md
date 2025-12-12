# OpenVINO 모델 추론 - OpenCV 활용

OpenCV의 DNN 모듈을 사용하여 OpenVINO IR 형식 모델을 로드하고 추론하는 Python 코드입니다.

## 요구사항

- Python 3.6 이상
- OpenCV 4.5.0 이상 (DNN 모듈 포함)
- NumPy
- OpenVINO IR 형식 모델 파일 (.xml, .bin)

## 설치

```bash
pip install -r requirements.txt
```

또는 직접 설치:

```bash
pip install opencv-python numpy
```

## 사용 방법

### 1. 기본 사용법

```bash
python openvino_inference_opencv.py \
    --model-xml model.xml \
    --model-bin model.bin \
    --image input_image.jpg \
    --device CPU
```

### 2. 커스텀 파라미터 사용

```bash
python openvino_inference_opencv.py \
    --model-xml model.xml \
    --image input_image.jpg \
    --device CPU \
    --input-size 299 299 \
    --mean 104 117 123 \
    --scale 0.00392156862745098
```

### 3. Python 코드에서 사용

```python
from openvino_inference_opencv import OpenVINOInference

# 모델 로드
inference = OpenVINOInference('model.xml', 'model.bin', device='CPU')

# 이미지 추론
original_image, outputs = inference.infer_image('input_image.jpg')

# 결과 처리
results = inference.postprocess_classification(outputs, top_k=5)
for result in results:
    print(f"클래스 ID: {result['class_id']}, 확률: {result['confidence']:.4f}")
```

## 주요 기능

- **OpenVINO IR 모델 지원**: .xml과 .bin 파일을 사용하여 모델 로드
- **다양한 디바이스 지원**: CPU, GPU, MYRIAD (VPU)
- **유연한 전처리**: 입력 크기, 평균값, 스케일 팩터 커스터마이징 가능
- **배치 추론 지원**: 여러 이미지를 한 번에 처리
- **분류 모델 후처리**: 상위 k개 결과 추출 기능

## 모델 준비

OpenVINO 모델은 IR (Intermediate Representation) 형식이어야 합니다:
- `.xml` 파일: 모델 구조 정의
- `.bin` 파일: 모델 가중치

기존 모델을 OpenVINO IR 형식으로 변환하려면 OpenVINO Model Optimizer를 사용하세요.

## 예제

`example_usage.py` 파일에 다양한 사용 예제가 포함되어 있습니다:

- 기본 사용법
- 커스텀 전처리
- 배치 추론
- 객체 감지 모델

## 주의사항

- OpenCV가 Inference Engine을 지원하도록 빌드되어 있어야 합니다
- GPU 사용 시 OpenCL 드라이버가 설치되어 있어야 합니다
- 모델에 따라 전처리 파라미터(입력 크기, 평균값 등)가 다를 수 있습니다

## 참고

- [OpenCV DNN 모듈 문서](https://docs.opencv.org/master/d6/d0f/group__dnn.html)
- [OpenVINO 공식 문서](https://docs.openvino.ai/)
