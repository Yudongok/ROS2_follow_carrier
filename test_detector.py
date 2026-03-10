"""
웹캠으로 사람 감지 테스트.
- 사람: 초록 바운딩박스 + 신뢰도
- 기타 객체: 빨간 바운딩박스 + 클래스명
"""
# OpenCV에서는 BGR(Blue, Green, Red) 순서를 기본으로 사용.
import cv2
from detector import PersonDetector


def main():
    detector = PersonDetector(confidence=0.5)
    cap = cv2.VideoCapture(0)

    print("=== Person Detector Test ===")
    print("q: 종료")
    print("s: 현재 프레임 저장")

    frame_count = 0

    # 카메라 무한 루프 (프레임 읽기)
    # 1초에 몇장(FPS)를 처리하는지는 웹캡의 성능과 칩의 성능에 따라 자연스럽게 결정됨.
    while cap.isOpened():
        ret, frame = cap.read() # 웹캠이 켜져있는 동안 계속해서 사진 1장씩 찍어옴.
        if not ret: # ret은 사진을 무사히 가져왔는지 알려주는 신호(True/False).
            break

        # frame을 AI에게 던져주고 persons에서는 '사람'들의 정보만 리스트로 담고
        # obstacles는 일단 모든 물체를 찾은 뒤 파이썬의 리스트 내포 문법을 사용해서 클래스 ID가 0이 아닌 것들만 모아서 장애물로 치라는 필터링.
        # 사람 감지 (사진 분석)
        persons = detector.detect(frame)

        # 전체 객체 감지 (장애물 분류용)
        all_objects = detector.detect_all(frame)
        obstacles = [obj for obj in all_objects if obj['class_id'] != 0]

        # 사람 표시 (초록색)
        for i, person in enumerate(persons):
            x1, y1, x2, y2 = person['bbox']
            conf = person['confidence']
            cx, cy = person['center']

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) # 여기서 2는 선의 두께
            label = f"Person {i+1}: {conf:.2f}"
            # putText는 네모 상단(y1-10)에 Person1: 0.85와 같은 글씨를 적어줌.
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            # 타겟의 정중앙 좌표에 반지름 5짜리 꽉 찬(-1) 초록색 점을 찍어줌.
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

        # 장애물 표시 (빨간색)
        for obj in obstacles:
            x1, y1, x2, y2 = obj['bbox']
            label = f"{obj['class_name']}: {obj['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # 정보 표시
        info = f"Persons: {len(persons)} | Obstacles: {len(obstacles)}"
        cv2.putText(frame, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 각종 네모와 글씨가 덧글진 최종 frame을 팝업창에 띄워주므
        cv2.imshow('Person Detector', frame)

        # 0.001초 동안 사용자가 키보드 누르길 기다림.
        key = cv2.waitKey(1) & 0xFF
        # q누르면 break로 루프 깨고 프로그램 종료
        if key == ord('q'):
            break
        # s 누르면 현재 보고있는 화면 저장
        elif key == ord('s'):
            filename = f"capture_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved: {filename}")
            frame_count += 1

    # 프로그램이 끝날 때 사용 권한을 놔주고(release), 띄워놨던 팝업창들을 깔끔하게 모두 닫음.
    cap.release()
    cv2.destroyAllWindows()

    print("Test finished.")


if __name__ == '__main__':
    main()