"""
OpenCV DNN 모듈을 활용한 OpenVINO 모델 Inference 예제 (Python)

OpenCV의 DNN 모듈은 OpenVINO를 백엔드로 사용하여 
IR 모델(.xml, .bin)을 로드하고 inference를 수행할 수 있습니다.
"""

import cv2
import numpy as np
import time
from typing import List, Tuple, Optional
from dataclasses import dataclass


class OpenVINOClassifier:
    """이미지 분류를 위한 OpenVINO 모델 클래스"""
    
    def __init__(self, model_xml: str, model_bin: str):
        """
        Args:
            model_xml: OpenVINO IR 모델 구조 파일 (.xml)
            model_bin: OpenVINO IR 모델 가중치 파일 (.bin)
        """
        # OpenVINO IR 모델 로드
        self.net = cv2.dnn.readNetFromModelOptimizer(model_xml, model_bin)
        
        if self.net.empty():
            raise RuntimeError(f"모델 로드 실패: {model_xml}")
        
        # OpenVINO 백엔드 및 타겟 설정
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        
        print(f"모델 로드 완료: {model_xml}")
    
    def set_target_gpu(self):
        """Intel GPU에서 실행하도록 설정"""
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
    
    def set_target_gpu_fp16(self):
        """FP16 정밀도로 GPU에서 실행"""
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL_FP16)
    
    def classify(self, image: np.ndarray, 
                 input_size: Tuple[int, int] = (224, 224),
                 scale: float = 1.0/255.0,
                 mean: Tuple[float, float, float] = (0, 0, 0),
                 swap_rb: bool = True) -> np.ndarray:
        """
        이미지 분류 수행
        
        Args:
            image: 입력 이미지 (BGR 형식)
            input_size: 네트워크 입력 크기
            scale: 스케일 팩터
            mean: 평균값 (빼기용)
            swap_rb: BGR -> RGB 변환 여부
            
        Returns:
            분류 확률 배열
        """
        # 이미지 전처리 - blob 생성
        blob = cv2.dnn.blobFromImage(
            image, 
            scalefactor=scale,
            size=input_size,
            mean=mean,
            swapRB=swap_rb,
            crop=False
        )
        
        # 네트워크에 입력 설정
        self.net.setInput(blob)
        
        # 추론 수행
        start_time = time.time()
        output = self.net.forward()
        inference_time = (time.time() - start_time) * 1000
        
        print(f"Inference 시간: {inference_time:.2f} ms")
        
        return output.flatten()
    
    def get_top_k(self, probs: np.ndarray, k: int = 5) -> List[Tuple[int, float]]:
        """
        Top-K 결과 반환
        
        Args:
            probs: 확률 배열
            k: 상위 몇 개를 반환할지
            
        Returns:
            (클래스 ID, 확률) 튜플 리스트
        """
        indices = np.argsort(probs)[::-1][:k]
        return [(int(idx), float(probs[idx])) for idx in indices]


@dataclass
class Detection:
    """객체 탐지 결과"""
    class_id: int
    confidence: float
    box: Tuple[int, int, int, int]  # x, y, width, height


class OpenVINODetector:
    """객체 탐지를 위한 OpenVINO 모델 클래스"""
    
    def __init__(self, model_xml: str, model_bin: str,
                 conf_threshold: float = 0.5, nms_threshold: float = 0.4):
        """
        Args:
            model_xml: OpenVINO IR 모델 구조 파일
            model_bin: OpenVINO IR 모델 가중치 파일
            conf_threshold: 신뢰도 임계값
            nms_threshold: NMS 임계값
        """
        self.net = cv2.dnn.readNetFromModelOptimizer(model_xml, model_bin)
        
        if self.net.empty():
            raise RuntimeError(f"모델 로드 실패: {model_xml}")
        
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        
        # 출력 레이어 이름 가져오기
        self.output_names = self.net.getUnconnectedOutLayersNames()
        
        print("객체 탐지 모델 로드 완료")
    
    def detect(self, image: np.ndarray, 
               input_size: Tuple[int, int] = (416, 416)) -> List[Detection]:
        """
        객체 탐지 수행
        
        Args:
            image: 입력 이미지
            input_size: 네트워크 입력 크기
            
        Returns:
            탐지 결과 리스트
        """
        blob = cv2.dnn.blobFromImage(
            image, 1.0/255.0, input_size, swapRB=True, crop=False
        )
        
        self.net.setInput(blob)
        
        start_time = time.time()
        outputs = self.net.forward(self.output_names)
        inference_time = (time.time() - start_time) * 1000
        
        print(f"Inference 시간: {inference_time:.2f} ms")
        
        return self._post_process(image, outputs, input_size)
    
    def _post_process(self, image: np.ndarray, outputs: List[np.ndarray],
                      input_size: Tuple[int, int]) -> List[Detection]:
        """후처리 - NMS 적용 및 결과 변환"""
        height, width = image.shape[:2]
        x_factor = width / input_size[0]
        y_factor = height / input_size[1]
        
        class_ids = []
        confidences = []
        boxes = []
        
        for output in outputs:
            for detection in output[0]:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.conf_threshold:
                    cx, cy, w, h = detection[:4]
                    
                    left = int((cx - w / 2) * x_factor)
                    top = int((cy - h / 2) * y_factor)
                    box_width = int(w * x_factor)
                    box_height = int(h * y_factor)
                    
                    class_ids.append(class_id)
                    confidences.append(float(confidence))
                    boxes.append([left, top, box_width, box_height])
        
        # NMS 적용
        indices = cv2.dnn.NMSBoxes(
            boxes, confidences, self.conf_threshold, self.nms_threshold
        )
        
        detections = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            detections.append(Detection(
                class_id=class_ids[idx],
                confidence=confidences[idx],
                box=tuple(boxes[idx])
            ))
        
        return detections
    
    def draw_detections(self, image: np.ndarray, detections: List[Detection],
                        class_names: Optional[List[str]] = None) -> np.ndarray:
        """탐지 결과 시각화"""
        result = image.copy()
        
        for det in detections:
            x, y, w, h = det.box
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            label = f"{det.confidence:.2f}"
            if class_names and det.class_id < len(class_names):
                label = f"{class_names[det.class_id]}: {label}"
            
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(result, (x, y - label_size[1] - 10),
                         (x + label_size[0], y), (0, 255, 0), -1)
            cv2.putText(result, label, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return result


def load_model(model_path: str, config_path: str = "", 
               framework: str = "") -> cv2.dnn.Net:
    """
    다양한 형식의 모델 로드 유틸리티
    
    지원 형식:
    - OpenVINO IR (.xml + .bin)
    - ONNX (.onnx)
    - Caffe (.prototxt + .caffemodel)
    - TensorFlow (.pb)
    - Darknet (.cfg + .weights)
    """
    if config_path:
        net = cv2.dnn.readNet(model_path, config_path, framework)
    else:
        net = cv2.dnn.readNet(model_path, "", framework)
    
    # OpenVINO 백엔드 설정
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    
    return net


def measure_performance(net: cv2.dnn.Net, blob: np.ndarray, 
                        iterations: int = 100) -> dict:
    """성능 측정"""
    # 워밍업
    for _ in range(10):
        net.setInput(blob)
        net.forward()
    
    # 측정
    times = []
    for _ in range(iterations):
        net.setInput(blob)
        start = time.time()
        net.forward()
        times.append((time.time() - start) * 1000)
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    
    result = {
        "avg_time_ms": avg_time,
        "std_time_ms": std_time,
        "fps": 1000.0 / avg_time,
        "min_time_ms": np.min(times),
        "max_time_ms": np.max(times)
    }
    
    print(f"평균 Inference 시간: {avg_time:.2f} ± {std_time:.2f} ms")
    print(f"FPS: {result['fps']:.2f}")
    
    return result


def print_layer_info(net: cv2.dnn.Net):
    """레이어 정보 출력"""
    layer_names = net.getLayerNames()
    print(f"총 레이어 수: {len(layer_names)}")
    for i, name in enumerate(layer_names):
        print(f"{i}: {name}")


# ImageNet 클래스 이름 (일부)
IMAGENET_CLASSES = [
    "tench", "goldfish", "great_white_shark", "tiger_shark", "hammerhead",
    # ... 더 많은 클래스
]


def main():
    """사용 예제"""
    
    print("=== OpenCV + OpenVINO Inference 예제 ===\n")
    
    # 예제 1: 이미지 분류
    print("1. 이미지 분류 예제")
    print("-" * 40)
    
    # OpenVINO IR 모델 경로
    # classifier_xml = "models/resnet50.xml"
    # classifier_bin = "models/resnet50.bin"
    
    # classifier = OpenVINOClassifier(classifier_xml, classifier_bin)
    
    # image = cv2.imread("test_image.jpg")
    # if image is not None:
    #     probs = classifier.classify(image)
    #     top_k = classifier.get_top_k(probs, k=5)
    #     
    #     print("Top-5 결과:")
    #     for class_id, prob in top_k:
    #         print(f"  Class {class_id}: {prob * 100:.2f}%")
    
    print("  (모델 파일이 필요합니다)")
    
    
    # 예제 2: 객체 탐지
    print("\n2. 객체 탐지 예제")
    print("-" * 40)
    
    # detector_xml = "models/yolov5.xml"
    # detector_bin = "models/yolov5.bin"
    
    # detector = OpenVINODetector(detector_xml, detector_bin)
    # detections = detector.detect(image)
    # result_image = detector.draw_detections(image, detections)
    # cv2.imwrite("detection_result.jpg", result_image)
    
    print("  (모델 파일이 필요합니다)")
    
    
    # 예제 3: ONNX 모델 직접 사용
    print("\n3. ONNX 모델 사용 예제")
    print("-" * 40)
    
    # onnx_net = load_model("models/model.onnx")
    # blob = cv2.dnn.blobFromImage(image, 1.0/255.0, (224, 224))
    # measure_performance(onnx_net, blob)
    
    print("  (모델 파일이 필요합니다)")
    
    
    # 예제 4: 배치 처리
    print("\n4. 배치 처리 예제")
    print("-" * 40)
    
    # images = [image1, image2, image3, image4]
    # batch_blob = cv2.dnn.blobFromImages(images, 1.0/255.0, (224, 224))
    # net.setInput(batch_blob)
    # batch_output = net.forward()
    
    print("  (모델 파일이 필요합니다)")
    
    
    # 예제 5: 다양한 백엔드/타겟 설정
    print("\n5. 백엔드/타겟 설정 옵션")
    print("-" * 40)
    print("""
    # 백엔드 옵션:
    # cv2.dnn.DNN_BACKEND_DEFAULT         - 기본 (OpenCV)
    # cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE - OpenVINO
    # cv2.dnn.DNN_BACKEND_OPENCV          - OpenCV DNN
    # cv2.dnn.DNN_BACKEND_CUDA            - NVIDIA CUDA
    
    # 타겟 옵션:
    # cv2.dnn.DNN_TARGET_CPU              - CPU
    # cv2.dnn.DNN_TARGET_OPENCL           - Intel GPU (OpenCL)
    # cv2.dnn.DNN_TARGET_OPENCL_FP16      - Intel GPU FP16
    # cv2.dnn.DNN_TARGET_CUDA             - NVIDIA GPU
    # cv2.dnn.DNN_TARGET_CUDA_FP16        - NVIDIA GPU FP16
    """)
    
    print("\n모든 예제 완료!")


if __name__ == "__main__":
    main()
