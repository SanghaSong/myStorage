"""
OpenVINO 모델을 OpenCV DNN 모듈을 사용하여 추론하는 예제
OpenCV 4.5.4 이상에서 OpenVINO 백엔드를 지원합니다.
"""

import cv2
import numpy as np
import argparse
from pathlib import Path


class OpenVINOInference:
    """OpenCV DNN 모듈을 사용한 OpenVINO 모델 추론 클래스"""
    
    def __init__(self, model_xml, model_bin=None, device='CPU'):
        """
        Args:
            model_xml (str): OpenVINO IR 모델의 XML 파일 경로
            model_bin (str): OpenVINO IR 모델의 BIN 파일 경로 (None인 경우 자동으로 .bin 확장자로 추정)
            device (str): 추론 장치 ('CPU', 'GPU', 'MYRIAD' 등)
        """
        self.model_xml = model_xml
        
        # BIN 파일 경로가 제공되지 않은 경우 자동으로 설정
        if model_bin is None:
            self.model_bin = str(Path(model_xml).with_suffix('.bin'))
        else:
            self.model_bin = model_bin
            
        self.device = device
        self.net = None
        self.input_name = None
        self.output_names = None
        
        self._load_model()
    
    def _load_model(self):
        """모델을 로드하고 OpenVINO 백엔드를 설정합니다."""
        print(f"모델 로딩 중: {self.model_xml}")
        
        # OpenCV DNN 모듈을 사용하여 OpenVINO 모델 로드
        self.net = cv2.dnn.readNetFromModelOptimizer(self.model_xml, self.model_bin)
        
        # OpenVINO 백엔드 설정
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
        
        # 디바이스 설정
        if self.device == 'CPU':
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        elif self.device == 'GPU':
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
        elif self.device == 'MYRIAD':
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_MYRIAD)
        else:
            print(f"경고: 알 수 없는 디바이스 '{self.device}', CPU로 설정합니다.")
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        
        print(f"모델 로딩 완료. 디바이스: {self.device}")
    
    def preprocess(self, image, input_size=(224, 224), mean=(0, 0, 0), scale=1.0, swap_rb=True):
        """
        이미지 전처리
        
        Args:
            image (np.ndarray): 입력 이미지 (BGR 형식)
            input_size (tuple): 모델 입력 크기 (width, height)
            mean (tuple): 평균값 (R, G, B)
            scale (float): 스케일 팩터
            swap_rb (bool): RGB <-> BGR 변환 여부
            
        Returns:
            np.ndarray: 전처리된 blob
        """
        # OpenCV의 blobFromImage 함수를 사용하여 전처리
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=scale,
            size=input_size,
            mean=mean,
            swapRB=swap_rb,
            crop=False
        )
        return blob
    
    def infer(self, blob):
        """
        추론 실행
        
        Args:
            blob (np.ndarray): 전처리된 입력 데이터
            
        Returns:
            np.ndarray or list: 추론 결과
        """
        # 입력 설정
        self.net.setInput(blob)
        
        # 추론 실행
        output = self.net.forward()
        
        return output
    
    def infer_image(self, image_path, input_size=(224, 224), mean=(0, 0, 0), scale=1.0):
        """
        이미지 파일로부터 추론 실행
        
        Args:
            image_path (str): 이미지 파일 경로
            input_size (tuple): 모델 입력 크기
            mean (tuple): 평균값
            scale (float): 스케일 팩터
            
        Returns:
            tuple: (추론 결과, 원본 이미지)
        """
        # 이미지 로드
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
        
        # 전처리
        blob = self.preprocess(image, input_size, mean, scale)
        
        # 추론
        output = self.infer(blob)
        
        return output, image


# 예제: 이미지 분류 모델
class ImageClassifier(OpenVINOInference):
    """이미지 분류를 위한 OpenVINO 모델"""
    
    def __init__(self, model_xml, model_bin=None, labels_path=None, device='CPU'):
        super().__init__(model_xml, model_bin, device)
        self.labels = self._load_labels(labels_path) if labels_path else None
    
    def _load_labels(self, labels_path):
        """라벨 파일 로드"""
        with open(labels_path, 'r', encoding='utf-8') as f:
            labels = [line.strip() for line in f.readlines()]
        return labels
    
    def predict(self, image_path, top_k=5):
        """
        이미지 분류 예측
        
        Args:
            image_path (str): 이미지 파일 경로
            top_k (int): 상위 k개 결과 반환
            
        Returns:
            list: [(클래스 인덱스, 확률, 라벨)] 리스트
        """
        # 추론 실행
        output, image = self.infer_image(
            image_path,
            input_size=(224, 224),
            mean=(0, 0, 0),
            scale=1.0
        )
        
        # Softmax 적용 (필요한 경우)
        probs = output.flatten()
        
        # 상위 k개 결과 추출
        top_indices = np.argsort(probs)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            label = self.labels[idx] if self.labels and idx < len(self.labels) else f"Class {idx}"
            results.append((idx, probs[idx], label))
        
        return results, image


# 예제: 객체 탐지 모델
class ObjectDetector(OpenVINOInference):
    """객체 탐지를 위한 OpenVINO 모델"""
    
    def __init__(self, model_xml, model_bin=None, labels_path=None, device='CPU', confidence_threshold=0.5):
        super().__init__(model_xml, model_bin, device)
        self.labels = self._load_labels(labels_path) if labels_path else None
        self.confidence_threshold = confidence_threshold
    
    def _load_labels(self, labels_path):
        """라벨 파일 로드"""
        with open(labels_path, 'r', encoding='utf-8') as f:
            labels = [line.strip() for line in f.readlines()]
        return labels
    
    def detect(self, image_path, input_size=(300, 300)):
        """
        객체 탐지 수행
        
        Args:
            image_path (str): 이미지 파일 경로
            input_size (tuple): 모델 입력 크기
            
        Returns:
            tuple: (탐지 결과 리스트, 원본 이미지)
        """
        # 추론 실행
        output, image = self.infer_image(
            image_path,
            input_size=input_size,
            mean=(0, 0, 0),
            scale=1.0
        )
        
        # 결과 파싱 (SSD 스타일 출력 가정)
        # output shape: [1, 1, N, 7] where 7 = [image_id, label, conf, x_min, y_min, x_max, y_max]
        detections = []
        h, w = image.shape[:2]
        
        for detection in output[0, 0]:
            confidence = detection[2]
            if confidence > self.confidence_threshold:
                class_id = int(detection[1])
                x_min = int(detection[3] * w)
                y_min = int(detection[4] * h)
                x_max = int(detection[5] * w)
                y_max = int(detection[6] * h)
                
                label = self.labels[class_id] if self.labels and class_id < len(self.labels) else f"Class {class_id}"
                
                detections.append({
                    'class_id': class_id,
                    'label': label,
                    'confidence': confidence,
                    'bbox': (x_min, y_min, x_max, y_max)
                })
        
        return detections, image
    
    def draw_detections(self, image, detections):
        """
        탐지 결과를 이미지에 그림
        
        Args:
            image (np.ndarray): 원본 이미지
            detections (list): 탐지 결과 리스트
            
        Returns:
            np.ndarray: 결과가 그려진 이미지
        """
        result_image = image.copy()
        
        for det in detections:
            x_min, y_min, x_max, y_max = det['bbox']
            label = det['label']
            confidence = det['confidence']
            
            # 바운딩 박스 그리기
            cv2.rectangle(result_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # 라벨 텍스트
            text = f"{label}: {confidence:.2f}"
            cv2.putText(result_image, text, (x_min, y_min - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return result_image


def main():
    parser = argparse.ArgumentParser(description='OpenVINO 모델을 OpenCV로 추론')
    parser.add_argument('--model', type=str, required=True, help='OpenVINO IR 모델 XML 파일 경로')
    parser.add_argument('--bin', type=str, default=None, help='OpenVINO IR 모델 BIN 파일 경로')
    parser.add_argument('--image', type=str, required=True, help='입력 이미지 경로')
    parser.add_argument('--device', type=str, default='CPU', help='추론 디바이스 (CPU, GPU, MYRIAD)')
    parser.add_argument('--labels', type=str, default=None, help='라벨 파일 경로')
    parser.add_argument('--task', type=str, default='classification', choices=['classification', 'detection'],
                       help='작업 유형 (classification 또는 detection)')
    parser.add_argument('--output', type=str, default='output.jpg', help='출력 이미지 경로')
    
    args = parser.parse_args()
    
    try:
        if args.task == 'classification':
            print("=== 이미지 분류 모드 ===")
            classifier = ImageClassifier(args.model, args.bin, args.labels, args.device)
            results, image = classifier.predict(args.image)
            
            print("\n예측 결과:")
            for idx, prob, label in results:
                print(f"  {label}: {prob:.4f} ({prob*100:.2f}%)")
            
        elif args.task == 'detection':
            print("=== 객체 탐지 모드 ===")
            detector = ObjectDetector(args.model, args.bin, args.labels, args.device)
            detections, image = detector.detect(args.image)
            
            print(f"\n탐지된 객체 수: {len(detections)}")
            for det in detections:
                print(f"  {det['label']}: {det['confidence']:.4f} at {det['bbox']}")
            
            # 결과 시각화
            result_image = detector.draw_detections(image, detections)
            cv2.imwrite(args.output, result_image)
            print(f"\n결과 이미지 저장됨: {args.output}")
    
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
