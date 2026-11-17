
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

# Configuration
MODEL_PATH = Path(__file__).resolve().parent / "gesture_recognizer.task"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Download gesture_recognizer.task and save it at: {MODEL_PATH}"
    )

GESTURE_MAP = {
    "Closed_Fist": "R",
    "Open_Palm": "P",
    "Victory": "S",
}

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
RunningMode = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
)

# Open webcam (Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Webcam running. Press Q to exit.")

last_timestamp = -1

opponent_hands = None

try:
    with GestureRecognizer.create_from_options(options) as recognizer:
        while True:
            success, frame = cap.read()

            if not success:
                break

            # Mirror the image for natural webcam interaction
            frame = cv2.flip(frame, 1)

            # OpenCV BGR -> MediaPipe RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000
            timestamp_ms = max(timestamp_ms, last_timestamp + 1)
            last_timestamp = timestamp_ms

            result = recognizer.recognize_for_video(
                mp_image, timestamp_ms
            )
            
            # Collect detected hands
            hands = []

            for i, landmarks in enumerate(result.hand_landmarks):
                if not result.gestures[i]:
                    continue

                prediction = result.gestures[i][0]
                gesture = GESTURE_MAP.get(
                    prediction.category_name, "Unknown"
                )

                hands.append({
                    "x": landmarks[0].x,
                    "gesture": gesture
                })

            # Only accept exactly two recognized hands
            if len(hands) == 2 and all(
                hand["gesture"] != "Unknown" for hand in hands
            ):
                # Sort left to right on the webcam display
                hands.sort(key=lambda hand: hand["x"])

                # Save both gestures into a single list
                opponent_hands = [
                    hands[0]["gesture"],
                    hands[1]["gesture"]
                ]

                print("Opponent hands:", opponent_hands)

                # Stop webcam processing after successful recognition
                break


            height, width = frame.shape[:2]

            for i, landmarks in enumerate(result.hand_landmarks):
                xs = [point.x for point in landmarks]
                ys = [point.y for point in landmarks]

                x1 = max(0, int(min(xs) * width) - 20)
                y1 = max(0, int(min(ys) * height) - 20)
                x2 = min(width - 1, int(max(xs) * width) + 20)
                y2 = min(height - 1, int(max(ys) * height) + 20)

                gesture = "Unknown"
                confidence = 0.0

                if i < len(result.gestures) and result.gestures[i]:
                    prediction = result.gestures[i][0]

                    gesture = GESTURE_MAP.get(
                        prediction.category_name, "Unknown"
                    )
                    confidence = prediction.score

                # Draw bounding box
                cv2.rectangle(
                    frame, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

                # Draw hand landmarks
                for point in landmarks:
                    px = int(point.x * width)
                    py = int(point.y * height)

                    cv2.circle(
                        frame, (px, py), 3,
                        (0, 255, 255), -1
                    )

                # Label the detected gesture
                label = f"{gesture} ({confidence:.0%})"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                f"Hands detected: {len(result.hand_landmarks)}/2",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("RPS Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

if opponent_hands is not None:
    print("Final result:", opponent_hands)

    # Pass to your game-theory algorithm here