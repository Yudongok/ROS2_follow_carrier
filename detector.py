"""
YOLO 기반 사람 감지 모듈.
바운딩박스 추출 + 사람만 필터링 + 신뢰도 기반 정렬.
"""
from ultralytics import YOLO
import numpy as np


class PersonDetector:
    # 가볍고 빠른 YOLOv8 Nano 모델을 불러옴. 실시간 사용하려면 Nano버전이 필수임.
    # confidence=0.5는 AI가 추론한 신뢰도가 50% 이상일 때만 결과로 인정. 너무 낮으면 그림자도 사람으로 오해하고, 너무 높으면 사람을 놓침.
    def __init__(self, model_name='yolov8n.pt', confidence=0.5):
        """
        Args:
            model_name: YOLO 모델 (nano가 엣지 디바이스용)
            confidence: 최소 신뢰도 임계값
        """
        self.model = YOLO(model_name)
        self.confidence = confidence
        # YOLO는 'COCO데이터셋'에서 80가지 물체 사진들로 학습됨. 이 데이터셋의 0번 인덱스가 '사람'임.
        self.PERSON_CLASS_ID = 0  

    # 사람만 찾아내는 함수.
    # 웹캠에서 들어온 사진 한 장(frame)을 받아, 오직 사람의 위치와 정보만 리스트로 뽑아주는 함수.
    def detect(self, frame):
        """
        프레임에서 사람을 감지하고 바운딩박스 목록을 반환.

        Args:
            frame: BGR 이미지 (numpy array)

        Returns:
            list of dict: 각 사람의 정보
            [
                {
                    'bbox': (x1, y1, x2, y2),    # 바운딩박스 좌표
                    'center': (cx, cy),            # 중심점
                    'confidence': 0.92,            # 신뢰도
                    'area': 15000,                 # 바운딩박스 면적
                    'crop': numpy array,           # 잘라낸 이미지 (Re-ID용)
                },
                ...
            ]
        """
        # AI실행. 한 줄로 AI가 사진 속 모든 물체를 스캔함.
        results = self.model(frame, verbose=False, conf=self.confidence)
        persons = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])

                # 사람만 필터링. 찾아낸 물체중 ID가 0번(사람)이 아니면 무시(continue).
                if cls_id != self.PERSON_CLASS_ID:
                    continue

                conf = float(boxes.conf[i])
                # 좌표 변환(PyTorch -> NumPy)
                # AI모델은 기본적으로 GPU/NPU위에서 돌아가는 Tensor라는 특수한 데이터 형태를 사용.
                # 이걸 파이썬에서 다루기 위해 .cpu() 일반 메모리로 내리고, .numpy() 배열로 바꾼 뒤, 픽셀 좌표니까 정수(`.astype(int)`)로 변환.
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

                # 바운딩박스 유효성 검사
                # 사람이 카메라 화면 밖으로 반쯤 걸쳐서 나갔을때, 박스 좌표가 음수가 되거나 화면 크기를 초과해서 프로그램이 뻗어버리는걸 막아줌.
                h, w = frame.shape[:2]
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                area = (x2 - x1) * (y2 - y1)

                # 사람 영역 잘라내기 (Re-ID에서 사용)
                crop = frame[y1:y2, x1:x2].copy()

                persons.append({
                    'bbox': (x1, y1, x2, y2),
                    'center': (cx, cy),
                    'confidence': conf,
                    'area': area,
                    'crop': crop,
                })

        # 신뢰도 높은 순으로 정렬
        persons.sort(key=lambda p: p['confidence'], reverse=True)
        return persons

    # 모든 장애물 찾기
    def detect_all(self, frame):
        """
        사람 포함 모든 객체를 감지. 장애물 분류용.

        Returns:
            list of dict: 각 객체의 정보
            [
                {
                    'bbox': (x1, y1, x2, y2),
                    'class_name': 'chair',
                    'class_id': 56,
                    'confidence': 0.85,
                },
                ...
            ]
        """
        results = self.model(frame, verbose=False, conf=self.confidence)
        objects = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf = float(boxes.conf[i])
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
                
                # 이 물체가 의자인지 화분인지 영문 이름을 직접 가져옴.
                class_name = self.model.names[cls_id]

                objects.append({
                    'bbox': (x1, y1, x2, y2),
                    'class_name': class_name,
                    'class_id': cls_id,
                    'confidence': conf,
                })

        return objects