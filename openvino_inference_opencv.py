#!/usr/bin/env python3
"""
OpenCV를 활용한 OpenVINO 모델 추론 예제
OpenCV의 DNN 모듈을 사용하여 OpenVINO IR 형식(.xml, .bin) 모델을 로드하고 추론합니다.
"""

import cv2
import numpy as np
import argparse
import os
from pathlib import Path


class OpenVINOInference:
    """OpenCV DNN을 사용한 OpenVINO 모델 추론 클래스"""
    
    def __init__(self, model_xml_path, model_bin_path=None, device='CPU'):
        """
        Args:
            model_xml_path: OpenVINO 모델의 .xml 파일 경로
            model_bin_path: OpenVINO 모델의 .bin 파일 경로 (None이면 .xml과 같은 디렉토리에서 자동 검색)
            device: 추론 디바이스 ('CPU', 'GPU', 'MYRIAD' 등)
        """
        self.model_xml_path = model_xml_path
        self.device = device
        
        # .bin 파일 경로 설정
        if model_bin_path is None:
            model_bin_path = model_xml_path.replace('.xml', '.bin')
        
        if not os.path.exists(model_xml_path):
            raise FileNotFoundError(f"모델 XML 파일을 찾을 수 없습니다: {model_xml_path}")
        if not os.path.exists(model_bin_path):
            raise FileNotFoundError(f"모델 BIN 파일을 찾을 수 없습니다: {model_bin_path}")
        
        # OpenCV DNN을 사용하여 OpenVINO 모델 로드
        print(f"모델 로딩 중: {model_xml_path}")
        self.net = cv2.dnn.readNetFromModelOptimizer(model_xml_path, model_bin_path)
        
        # 디바이스 설정
        if device == 'CPU':
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        elif device == 'GPU':
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
        elif device == 'MYRIAD':
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_MYRIAD)
        
        # 입력 레이어 이름 가져오기
        self.input_layer_names = self.net.getUnconnectedOutLayersNames()
        print(f"입력 레이어: {self.input_layer_names}")
        
        # 출력 레이어 이름 가져오기
        self.output_layer_names = self.net.getUnconnectedOutLayersNames()
        print(f"출력 레이어: {self.output_layer_names}")
    
    def preprocess_image(self, image_path, input_size=(224, 224), mean=(0, 0, 0), scale=1.0):
        """
        이미지 전처리
        
        Args:
            image_path: 입력 이미지 경로
            input_size: 모델 입력 크기 (width, height)
            mean: 평균값 (B, G, R)
            scale: 스케일 팩터
        
        Returns:
            전처리된 이미지 blob
        """
        # 이미지 읽기
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"이미지를 읽을 수 없습니다: {image_path}")
        
        # 이미지 크기 조정 및 전처리
        blob = cv2.dnn.blobFromImage(
            image, 
            scalefactor=scale,
            size=input_size,
            mean=mean,
            swapRB=True,  # BGR -> RGB
            crop=False
        )
        
        return blob, image
    
    def infer(self, blob):
        """
        모델 추론 수행
        
        Args:
            blob: 전처리된 이미지 blob
        
        Returns:
            추론 결과
        """
        # 네트워크에 입력 설정
        self.net.setInput(blob)
        
        # 추론 수행
        outputs = self.net.forward()
        
        return outputs
    
    def postprocess_classification(self, outputs, top_k=5):
        """
        분류 모델 결과 후처리
        
        Args:
            outputs: 모델 출력
            top_k: 상위 k개 결과 반환
        
        Returns:
            상위 k개 클래스와 확률
        """
        # 출력이 리스트인 경우 첫 번째 요소 사용
        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]
        
        # 출력이 다차원인 경우 첫 번째 배치 사용
        if len(outputs.shape) > 1:
            outputs = outputs[0]
        
        # 상위 k개 인덱스 찾기
        top_indices = np.argsort(outputs)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                'class_id': int(idx),
                'confidence': float(outputs[idx])
            })
        
        return results
    
    def infer_image(self, image_path, input_size=(224, 224), mean=(0, 0, 0), scale=1.0/255.0):
        """
        이미지에 대한 전체 추론 파이프라인
        
        Args:
            image_path: 입력 이미지 경로
            input_size: 모델 입력 크기
            mean: 평균값
            scale: 스케일 팩터
        
        Returns:
            원본 이미지와 추론 결과
        """
        # 전처리
        blob, original_image = self.preprocess_image(image_path, input_size, mean, scale)
        
        # 추론
        outputs = self.infer(blob)
        
        return original_image, outputs


def main():
    parser = argparse.ArgumentParser(description='OpenCV를 사용한 OpenVINO 모델 추론')
    parser.add_argument('--model-xml', type=str, required=True,
                        help='OpenVINO 모델 XML 파일 경로')
    parser.add_argument('--model-bin', type=str, default=None,
                        help='OpenVINO 모델 BIN 파일 경로 (선택사항)')
    parser.add_argument('--image', type=str, required=True,
                        help='추론할 이미지 파일 경로')
    parser.add_argument('--device', type=str, default='CPU',
                        choices=['CPU', 'GPU', 'MYRIAD'],
                        help='추론 디바이스 (기본값: CPU)')
    parser.add_argument('--input-size', type=int, nargs=2, default=[224, 224],
                        metavar=('WIDTH', 'HEIGHT'),
                        help='모델 입력 크기 (기본값: 224 224)')
    parser.add_argument('--mean', type=float, nargs=3, default=[0, 0, 0],
                        metavar=('B', 'G', 'R'),
                        help='평균값 (기본값: 0 0 0)')
    parser.add_argument('--scale', type=float, default=1.0/255.0,
                        help='스케일 팩터 (기본값: 0.00392156862745098)')
    
    args = parser.parse_args()
    
    try:
        # 모델 로드
        inference_engine = OpenVINOInference(
            args.model_xml,
            args.model_bin,
            args.device
        )
        
        # 이미지 추론
        print(f"\n이미지 추론 중: {args.image}")
        original_image, outputs = inference_engine.infer_image(
            args.image,
            tuple(args.input_size),
            tuple(args.mean),
            args.scale
        )
        
        # 결과 출력
        print("\n추론 결과:")
        print(f"출력 shape: {outputs.shape if hasattr(outputs, 'shape') else type(outputs)}")
        
        # 분류 모델인 경우 상위 5개 결과 출력
        if isinstance(outputs, np.ndarray) and len(outputs.shape) <= 2:
            results = inference_engine.postprocess_classification(outputs, top_k=5)
            print("\n상위 5개 예측:")
            for i, result in enumerate(results, 1):
                print(f"{i}. 클래스 ID: {result['class_id']}, 확률: {result['confidence']:.4f}")
        
        print("\n추론 완료!")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
