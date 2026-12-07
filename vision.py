from dataclasses import dataclass
from pathlib import Path
from time import monotonic

MODEL_PATH = Path(__file__).resolve().parent / "runs/detect/rps_finetuned/weights/best.pt"
MIN_CONFIDENCE = 0.62
REQUIRED_STABLE_SECONDS = 1.0
DUPLICATE_OVERLAP = 0.65

GESTURE_MAP = {
    "rock": "R",
    "paper": "P",
    "scissors": "S",
}


@dataclass(frozen=True)
class HandDetection:
    bounds: tuple[float, float, float, float]
    gesture: str
    confidence: float

    @property
    def center_x(self) -> float:
        return (self.bounds[0] + self.bounds[2]) / 2

    @property
    def center_y(self) -> float:
        return (self.bounds[1] + self.bounds[3]) / 2


def boxes_overlap(first: HandDetection, second: HandDetection) -> bool:
    ax1, ay1, ax2, ay2 = first.bounds
    bx1, by1, bx2, by2 = second.bounds
    width = min(ax2, bx2) - max(ax1, bx1)
    height = min(ay2, by2) - max(ay1, by1)
    if width <= 0 or height <= 0:
        return False

    # Use the smaller box's area so a fist box inside a palm box is a duplicate.
    smaller_area = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
    return width * height >= DUPLICATE_OVERLAP * smaller_area


def distinct_hands(detections: list[HandDetection]) -> list[HandDetection]:
    hands = []
    for detection in sorted(detections, key=lambda hand: hand.confidence, reverse=True):
        x1, y1, x2, y2 = detection.bounds
        if x2 <= x1 or y2 <= y1:
            continue
        if not any(boxes_overlap(detection, hand) for hand in hands):
            hands.append(detection)
    return hands


class StableReading:
    """Measure elapsed time across matching, valid camera observations."""

    def __init__(self):
        self.candidate: tuple[str, ...] | str | None = None
        self.stable_seconds = 0.0
        self._started_at = 0.0

    def _agrees(self, reading: tuple[str, ...] | str | None, observed_at: float | None) -> bool:
        now = monotonic() if observed_at is None else observed_at
        if reading is None or reading != self.candidate:
            self.candidate = reading
            self._started_at = now
            self.stable_seconds = 0.0
            return False

        self.stable_seconds = now - self._started_at
        return self.stable_seconds >= REQUIRED_STABLE_SECONDS


class GestureConfirmation(StableReading):
    def update(self, hands: list[HandDetection], observed_at: float | None = None) -> list[str] | None:
        """Return the confirmed pair in left-to-right webcam order."""
        if len(hands) != 2:
            self._agrees(None, observed_at)
            return None

        left, right = sorted(hands, key=lambda hand: hand.center_x)
        pair = (left.gesture, right.gesture)
        return list(pair) if self._agrees(pair, observed_at) else None


def load_model():
    """Load the trained YOLO rock/paper/scissors model."""
    from ultralytics import YOLO

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained YOLO model not found at: {MODEL_PATH}")

    return YOLO(str(MODEL_PATH))


def detect_hands(model, frame, confidence=MIN_CONFIDENCE, image_size=None) -> list[HandDetection]:
    """Every distinct rock, paper or scissors hand the model finds in one BGR image."""
    # Without image_size, use the input size saved in the trained checkpoint.
    options = {} if image_size is None else {"imgsz": image_size}
    result = model.predict(
        source=frame,
        conf=confidence,
        verbose=False,
        **options,
    )[0]

    detections = []
    for box in result.boxes.cpu():
        class_id = int(box.cls.item())
        gesture = GESTURE_MAP.get(result.names[class_id].lower())
        if gesture is not None:
            detections.append(HandDetection(
                bounds=tuple(box.xyxy[0].tolist()),
                gesture=gesture,
                confidence=float(box.conf.item()),
            ))

    return distinct_hands(detections)


def recognize_opponent_hands() -> list[str] | None:
    """Read the webcam until a gesture pair is confirmed or capture ends."""
    import cv2

    model = load_model()
    print("Model classes:", model.names)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    confirmation = GestureConfirmation()

    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("Webcam running. Press Q to exit.")
        while True:
            success, frame = cap.read()
            if not success:
                return None

            captured_at = monotonic()
            frame = cv2.flip(frame, 1)
            hands = detect_hands(model, frame)
            opponent_hands = confirmation.update(hands, captured_at)

            color = (0, 255, 0)
            for hand in hands:
                x1, y1, x2, y2 = map(int, hand.bounds)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, f"{hand.gesture} ({hand.confidence:.0%})",
                    (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                )

            status = f"Hold both gestures: {confirmation.stable_seconds:.1f}/{REQUIRED_STABLE_SECONDS:g} s"
            if opponent_hands is not None:
                status = f"Confirmed: {' '.join(opponent_hands)}"

            cv2.putText(
                frame, f"Hands detected: {len(hands)}/2", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
            cv2.putText(
                frame, status, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
            cv2.imshow("RPS YOLO Recognition", frame)

            if opponent_hands is not None:
                cv2.waitKey(500)
                return opponent_hands

            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    opponent_hands = recognize_opponent_hands()
    if opponent_hands is not None:
        print("Final result:", opponent_hands)
