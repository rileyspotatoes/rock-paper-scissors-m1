"""Find hands with MediaPipe landmarks and read rock/paper/scissors from the fingers.

The YOLO model in vision.py was trained on hands held upright facing the
camera. Landmarks work at any angle, which the side-on and top-down views of
four hands need.
"""

from pathlib import Path

import numpy as np

from vision import HandDetection

MODEL_PATH = Path(__file__).resolve().parent / "models/hand_landmarker.task"
MIN_HAND_CONFIDENCE = 0.1  # low, because fists seen from the side score poorly
MAX_HANDS = 6
STRAIGHT_FINGER = 1.15  # a straight finger's tip is this much farther from the wrist than its middle joint
BOX_PADDING = 0.08  # landmarks sit inside the hand, so grow the box a little

WRIST = 0
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))  # (tip, middle joint) of index, middle, ring, little


def load_landmarker():
    """Load the MediaPipe hand landmark model."""
    import mediapipe as mp

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"MediaPipe hand landmark model not found at: {MODEL_PATH}")

    return mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=MIN_HAND_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_CONFIDENCE,
    ))


def gesture_from_landmarks(points) -> str:
    """Rock, paper or scissors from 21 hand landmarks given as (x, y) pixels.

    Counts straight fingers by distance from the wrist, so it does not matter
    which way the hand is turned.
    """
    points = np.asarray(points, dtype=float)
    wrist = points[WRIST]
    index, middle, ring, little = (
        bool(np.linalg.norm(points[tip] - wrist) > STRAIGHT_FINGER * np.linalg.norm(points[joint] - wrist))
        for tip, joint in FINGERS
    )
    straight = index + middle + ring + little
    if straight >= 3:
        return "P"
    if straight == 2 and (index or middle):
        return "S"
    return "R"


def find_hands(landmarker, image, region=None) -> list[HandDetection]:
    """Hands in a BGR image, optionally searching only region = (x1, y1, x2, y2).

    Searching a smaller region makes each hand larger for the model, which
    finds hands it misses in the full image. Boxes are in full-image pixels.
    """
    import mediapipe as mp

    left, top, right, bottom = region or (0, 0, image.shape[1], image.shape[0])
    rgb = np.ascontiguousarray(image[top:bottom, left:right, ::-1])
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    hands = []
    for marks, handedness in zip(result.hand_landmarks, result.handedness):
        points = np.array([(mark.x * rgb.shape[1] + left, mark.y * rgb.shape[0] + top) for mark in marks])
        (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
        pad = BOX_PADDING * max(x2 - x1, y2 - y1)
        hands.append(HandDetection(
            bounds=(float(x1 - pad), float(y1 - pad), float(x2 + pad), float(y2 + pad)),
            gesture=gesture_from_landmarks(points),
            # MediaPipe reports no detection score per hand; this is how sure it
            # is of left vs right, used only to choose between duplicate finds.
            confidence=float(handedness[0].score),
        ))
    return hands
