"""
간단한 OpenVINO + OpenCV 추론 예제
가장 기본적인 사용 방법을 보여줍니다.
"""

import cv2
import numpy as np


def simple_inference(model_xml, model_bin, image_path):
    """
    가장 간단한 OpenVINO 추론 예제
    
    Args:
        model_xml: OpenVINO IR 모델 XML 파일 경로
        model_bin: OpenVINO IR 모델 BIN 파일 경로
        image_path: 입력 이미지 경로
    """
    print("1. 모델 로딩...")
    # OpenVINO IR 모델 로드
    net = cv2.dnn.readNetFromModelOptimizer(model_xml, model_bin)
    
    # OpenVINO 백엔드 설정
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print("   모델 로딩 완료!")
    
    print("\n2. 이미지 로딩 및 전처리...")
    # 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
    print(f"   이미지 크기: {image.shape}")
    
    # 전처리: 이미지를 blob 형태로 변환
    # 일반적인 분류 모델의 경우
    blob = cv2.dnn.blobFromImage(
        image,
        size=(224, 224),      # 입력 크기 (모델에 따라 조정)
        mean=(0, 0, 0),       # 평균 빼기 (모델에 따라 조정)
        scalefactor=1.0,      # 스케일 팩터 (모델에 따라 조정)
        swapRB=True,          # BGR -> RGB 변환
        crop=False
    )
    print(f"   Blob 크기: {blob.shape}")
    
    print("\n3. 추론 실행...")
    # 네트워크에 입력 설정
    net.setInput(blob)
    
    # 추론 실행
    output = net.forward()
    print(f"   출력 크기: {output.shape}")
    
    print("\n4. 결과 처리...")
    # 결과를 1D 배열로 변환
    probs = output.flatten()
    
    # 상위 5개 클래스 찾기
    top5_indices = np.argsort(probs)[::-1][:5]
    
    print("\n=== 예측 결과 (상위 5개) ===")
    for i, idx in enumerate(top5_indices, 1):
        print(f"{i}. 클래스 {idx}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)")
    
    return probs, image


def object_detection_simple(model_xml, model_bin, image_path, confidence_threshold=0.5):
    """
    간단한 객체 탐지 예제
    
    Args:
        model_xml: OpenVINO IR 모델 XML 파일 경로
        model_bin: OpenVINO IR 모델 BIN 파일 경로
        image_path: 입력 이미지 경로
        confidence_threshold: 신뢰도 임계값
    """
    print("1. 모델 로딩...")
    # OpenVINO IR 모델 로드
    net = cv2.dnn.readNetFromModelOptimizer(model_xml, model_bin)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print("   모델 로딩 완료!")
    
    print("\n2. 이미지 로딩 및 전처리...")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
    
    h, w = image.shape[:2]
    print(f"   이미지 크기: {w}x{h}")
    
    # 전처리: 객체 탐지 모델의 경우
    blob = cv2.dnn.blobFromImage(
        image,
        size=(300, 300),      # 일반적인 SSD 모델 입력 크기
        mean=(0, 0, 0),
        scalefactor=1.0,
        swapRB=True,
        crop=False
    )
    
    print("\n3. 추론 실행...")
    net.setInput(blob)
    output = net.forward()
    
    print("\n4. 결과 처리...")
    # SSD 형식 출력: [1, 1, N, 7]
    # 7 = [image_id, label, confidence, x_min, y_min, x_max, y_max]
    
    detections = []
    for detection in output[0, 0]:
        confidence = detection[2]
        if confidence > confidence_threshold:
            class_id = int(detection[1])
            x_min = int(detection[3] * w)
            y_min = int(detection[4] * h)
            x_max = int(detection[5] * w)
            y_max = int(detection[6] * h)
            
            detections.append({
                'class_id': class_id,
                'confidence': confidence,
                'bbox': (x_min, y_min, x_max, y_max)
            })
            
            # 바운딩 박스 그리기
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            text = f"Class {class_id}: {confidence:.2f}"
            cv2.putText(image, text, (x_min, y_min - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    print(f"\n=== 탐지 결과 ===")
    print(f"탐지된 객체 수: {len(detections)}")
    for i, det in enumerate(detections, 1):
        print(f"{i}. 클래스 {det['class_id']}: {det['confidence']:.4f} at {det['bbox']}")
    
    # 결과 이미지 저장
    output_path = "detection_result.jpg"
    cv2.imwrite(output_path, image)
    print(f"\n결과 이미지 저장: {output_path}")
    
    return detections, image


def webcam_inference(model_xml, model_bin):
    """
    웹캠을 사용한 실시간 추론 예제
    
    Args:
        model_xml: OpenVINO IR 모델 XML 파일 경로
        model_bin: OpenVINO IR 모델 BIN 파일 경로
    """
    print("웹캠 초기화 중...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        raise ValueError("웹캠을 열 수 없습니다")
    
    print("모델 로딩 중...")
    net = cv2.dnn.readNetFromModelOptimizer(model_xml, model_bin)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    
    print("실시간 추론 시작 (종료하려면 'q' 키를 누르세요)")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 전처리
        blob = cv2.dnn.blobFromImage(
            frame,
            size=(224, 224),
            mean=(0, 0, 0),
            scalefactor=1.0,
            swapRB=True,
            crop=False
        )
        
        # 추론
        net.setInput(blob)
        output = net.forward()
        
        # 결과 처리
        probs = output.flatten()
        top_idx = np.argmax(probs)
        top_prob = probs[top_idx]
        
        # 결과 표시
        text = f"Class {top_idx}: {top_prob:.2f}"
        cv2.putText(frame, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('OpenVINO Webcam Inference', frame)
        
        # 'q' 키를 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("종료됨")


if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("OpenVINO + OpenCV 간단한 추론 예제")
    print("=" * 60)
    
    if len(sys.argv) < 4:
        print("\n사용법:")
        print("  이미지 분류:")
        print("    python simple_example.py <model.xml> <model.bin> <image.jpg>")
        print("\n  객체 탐지:")
        print("    python simple_example.py <model.xml> <model.bin> <image.jpg> detection")
        print("\n  웹캠 실시간:")
        print("    python simple_example.py <model.xml> <model.bin> webcam")
        sys.exit(1)
    
    model_xml = sys.argv[1]
    model_bin = sys.argv[2]
    
    try:
        if len(sys.argv) >= 4 and sys.argv[3] == "webcam":
            # 웹캠 모드
            webcam_inference(model_xml, model_bin)
        elif len(sys.argv) >= 5 and sys.argv[4] == "detection":
            # 객체 탐지 모드
            image_path = sys.argv[3]
            object_detection_simple(model_xml, model_bin, image_path)
        else:
            # 이미지 분류 모드
            image_path = sys.argv[3]
            simple_inference(model_xml, model_bin, image_path)
            
    except Exception as e:
        print(f"\n오류 발생: {e}")
        import traceback
        traceback.print_exc()
