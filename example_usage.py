#!/usr/bin/env python3
"""
OpenVINO 추론 사용 예제
간단한 사용 예제를 보여줍니다.
"""

import cv2
import numpy as np
from openvino_inference_opencv import OpenVINOInference


def example_basic_usage():
    """기본 사용 예제"""
    print("=" * 50)
    print("기본 사용 예제")
    print("=" * 50)
    
    # 모델 경로 설정 (실제 모델 경로로 변경 필요)
    model_xml = "model.xml"
    model_bin = "model.bin"
    image_path = "input_image.jpg"
    
    try:
        # 모델 로드
        inference = OpenVINOInference(model_xml, model_bin, device='CPU')
        
        # 이미지 추론
        original_image, outputs = inference.infer_image(image_path)
        
        # 결과 처리
        print(f"출력 shape: {outputs.shape}")
        
    except FileNotFoundError as e:
        print(f"파일을 찾을 수 없습니다: {e}")
        print("실제 모델 파일 경로로 변경해주세요.")


def example_custom_preprocessing():
    """커스텀 전처리 예제"""
    print("\n" + "=" * 50)
    print("커스텀 전처리 예제")
    print("=" * 50)
    
    model_xml = "model.xml"
    image_path = "input_image.jpg"
    
    try:
        inference = OpenVINOInference(model_xml, device='CPU')
        
        # 커스텀 전처리 파라미터 사용
        blob, original_image = inference.preprocess_image(
            image_path,
            input_size=(299, 299),  # Inception 모델 크기
            mean=(104, 117, 123),   # ImageNet 평균값
            scale=1.0/255.0
        )
        
        # 추론 수행
        outputs = inference.infer(blob)
        
        # 결과 출력
        print(f"Blob shape: {blob.shape}")
        print(f"출력 shape: {outputs.shape}")
        
    except FileNotFoundError as e:
        print(f"파일을 찾을 수 없습니다: {e}")


def example_batch_inference():
    """배치 추론 예제"""
    print("\n" + "=" * 50)
    print("배치 추론 예제")
    print("=" * 50)
    
    model_xml = "model.xml"
    image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]
    
    try:
        inference = OpenVINOInference(model_xml, device='CPU')
        
        # 여러 이미지 전처리
        blobs = []
        original_images = []
        for img_path in image_paths:
            blob, img = inference.preprocess_image(img_path)
            blobs.append(blob)
            original_images.append(img)
        
        # 배치로 결합
        batch_blob = np.concatenate(blobs, axis=0)
        print(f"배치 blob shape: {batch_blob.shape}")
        
        # 배치 추론
        outputs = inference.infer(batch_blob)
        print(f"배치 출력 shape: {outputs.shape}")
        
    except FileNotFoundError as e:
        print(f"파일을 찾을 수 없습니다: {e}")


def example_object_detection():
    """객체 감지 모델 예제 (YOLO, SSD 등)"""
    print("\n" + "=" * 50)
    print("객체 감지 모델 예제")
    print("=" * 50)
    
    model_xml = "detection_model.xml"
    image_path = "input_image.jpg"
    
    try:
        inference = OpenVINOInference(model_xml, device='CPU')
        
        # 객체 감지 모델은 보통 다른 입력 크기 사용
        blob, original_image = inference.preprocess_image(
            image_path,
            input_size=(416, 416),  # YOLO 크기 예시
            mean=(0, 0, 0),
            scale=1.0/255.0
        )
        
        outputs = inference.infer(blob)
        
        # 객체 감지 결과는 보통 [batch, num_detections, 7] 형태
        # [batch_id, class_id, confidence, x_min, y_min, x_max, y_max]
        print(f"출력 shape: {outputs.shape}")
        
        # 결과 파싱 (모델에 따라 다름)
        if len(outputs.shape) == 3:
            detections = outputs[0]  # 첫 번째 배치
            print(f"감지된 객체 수: {len(detections)}")
            
            # confidence threshold 적용
            threshold = 0.5
            filtered_detections = detections[detections[:, 2] > threshold]
            print(f"임계값 이상 객체 수: {len(filtered_detections)}")
        
    except FileNotFoundError as e:
        print(f"파일을 찾을 수 없습니다: {e}")


if __name__ == '__main__':
    example_basic_usage()
    example_custom_preprocessing()
    example_batch_inference()
    example_object_detection()
