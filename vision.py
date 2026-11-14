import cv2
import mediapipe as mp
from pathlib import Path
from math import dist

MODEL = Path(__file__).with_name("hand_landmarker.task")

#turn on webcam first
#generated initial, simple computer vision using mediapipe to detect hand gestures
def finger_extended(hand, tip, pip, mcp):
    wrist = hand[0]

    tip_dist = dist((hand[tip].x, hand[tip].y),
                    (wrist.x, wrist.y))

    pip_dist = dist((hand[pip].x, hand[pip].y),
                    (wrist.x, wrist.y))

    return tip_dist > pip_dist * 1.15


# Convert finger states into a gesture
def classify_gesture(hand):
    fingers = [
        finger_extended(hand, 8, 6, 5),    # Index
        finger_extended(hand, 12, 10, 9),  # Middle
        finger_extended(hand, 16, 14, 13), # Ring
        finger_extended(hand, 20, 18, 17)  # Pinky
    ]

    if fingers == [False, False, False, False]:
        return "rock"

    elif fingers == [True, True, True, True]:
        return "paper"

    elif fingers == [True, True, False, False]:
        return "scissors"

    return "unknown"


# Webcam detection
def detect_gesture():
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam")

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(
            options
        ) as detector:

            frame_number = 0

            while True:
                success, frame = camera.read()

                if not success:
                    break

                frame_number += 1

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = frame_number * 33

                result = detector.detect_for_video(
                    image, timestamp
                )

                gesture = "No hand"

                gestures = []
                for hand in result.hand_landmarks:
                    gesture = classify_gesture(hand)
                    gestures.append(gesture)
                if len(gestures) == 2 and "unknown" not in gestures:
                    opponent_hands = tuple(gestures)
                    print(opponent_hands)
                else:
                    opponent_hands = None

                cv2.putText(
                    frame,
                    f"Gesture: {gestures}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("Rock Paper Scissors", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_gesture()
