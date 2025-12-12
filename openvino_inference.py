import cv2
import numpy as np
import argparse
import sys

def main():
    # 인자 파싱 (옵션)
    parser = argparse.ArgumentParser(description='OpenCV + OpenVINO Inference Example')
    parser.add_argument('--model', type=str, required=True, help='Path to model (.xml or .onnx)')
    parser.add_argument('--config', type=str, default='', help='Path to config (.bin) if using .xml')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--device', type=str, default='CPU', help='Target device (CPU, GPU, MYRIAD)')
    
    args = parser.parse_args()

    # 모델 파일 존재 확인
    model_path = args.model
    config_path = args.config

    print(f"[INFO] 모델 로딩 중: {model_path}")
    
    try:
        # OpenCV DNN 모듈을 사용하여 네트워크 로드
        # 확장자에 따라 자동으로 판단하지만 명시적으로 readNet을 사용하면 범용적입니다.
        net = cv2.dnn.readNet(model_path, config_path)
    except Exception as e:
        print(f"[ERROR] 모델 로딩 실패: {e}")
        sys.exit(1)

    # OpenVINO 백엔드 및 타겟 설정
    print("[INFO] OpenVINO 백엔드 설정 중...")
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
    
    if args.device == 'CPU':
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    elif args.device == 'GPU':
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL) # Intel GPU 사용 시
    elif args.device == 'MYRIAD':
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_MYRIAD) # Neural Compute Stick 사용 시
    else:
        print(f"[WARNING] 알 수 없는 디바이스 '{args.device}', CPU로 설정합니다.")
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    # 이미지 로드
    image = cv2.imread(args.image)
    if image is None:
        print(f"[ERROR] 이미지를 읽을 수 없습니다: {args.image}")
        sys.exit(1)

    # 전처리 (모델에 따라 파라미터가 다를 수 있음)
    # 예: (1, 3, 224, 224) 크기로 리사이즈, 평균 빼기 없음, 스케일링 없음
    blob = cv2.dnn.blobFromImage(image, scalefactor=1.0, size=(224, 224), mean=(0, 0, 0), swapRB=True, crop=False)

    # 네트워크에 입력 설정
    net.setInput(blob)

    # 추론 실행
    print("[INFO] 추론 실행 중...")
    outputs = net.forward()

    # 결과 처리 (예제: 분류 모델이라고 가정)
    print(f"[INFO] 추론 완료. 출력 형태: {outputs.shape}")
    
    # 예시: 가장 높은 확률을 가진 클래스 출력 (Classification)
    outputs = outputs.flatten()
    class_id = np.argmax(outputs)
    confidence = outputs[class_id]
    
    print(f"[RESULT] 예측 클래스 ID: {class_id}, 신뢰도: {confidence:.4f}")

if __name__ == '__main__':
    main()
