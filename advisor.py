"""Read four hands from an image and advise Player 1 which hand to keep.

No pygame in here, so a notebook can use it directly:

    from advisor import HandReader, advise, load_image
    from players import POV

    reading = HandReader().read(load_image("photo.jpg"), POV)
    if reading.table:
        print(advise(reading.table.p1, reading.table.p2).summary)
    else:
        print(reading.problem)

read() finds hands with both models unless told otherwise:
read(image, layout, TRAINED) or read(image, layout, PRETRAINED) uses one alone.
"""

import random
import threading
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

import landmarks
import strategy
import vision
from players import LIVE, MIRROR, SIDE_BY_SIDE, HandCountError, Table, assign_players, player_of
from vision import HandDetection

NAMES = {"R": "Rock", "P": "Paper", "S": "Scissors"}
SIDES = ("left", "right")

# Which model finds the hands.
TRAINED = "trained"  # our YOLO model alone
PRETRAINED = "pretrained"  # MediaPipe's hand landmarks alone
BOTH = "both"  # the landmarks first, then the YOLO model for any hands they missed
DETECTORS = (TRAINED, PRETRAINED, BOTH)

READ_SIZE = 1280  # larger images are shrunk to this before reading; hands were found more reliably that way
ZONE_OVERLAP = 0.1  # each player's search area reaches this far past the middle of the image
FILL_IN_CONFIDENCE = 0.40


@dataclass(frozen=True)
class Reading:
    hands: list[HandDetection]  # every hand found, assigned to a player or not
    table: Table | None  # the four hands by player, when there are exactly two each
    problem: str  # why there is no table; empty when there is one


@dataclass(frozen=True)
class Advice:
    my_hands: tuple[str, str]  # (left, right)
    opponent_hands: tuple[str, str]
    keep_probabilities: tuple[Fraction, Fraction]  # chance to keep my left hand, my right hand
    keep: str  # "left" or "right": one recommendation drawn with those chances
    notes: tuple[str, ...]  # special cases the player should know about

    @property
    def drop(self) -> str:
        return SIDES[1 - SIDES.index(self.keep)]

    @property
    def summary(self) -> str:
        return " | ".join(
            f"Retain {side.title()} ({NAMES[hand]}): {float(chance):.1%}"
            for side, hand, chance in zip(SIDES, self.my_hands, self.keep_probabilities)
        )


def advise(my_hands, opponent_hands, rng=random) -> Advice:
    """Mixed-strategy advice for hands given as (left, right) pairs of "R", "P" or "S"."""
    my_hands, opponent_hands = tuple(my_hands), tuple(opponent_hands)
    chances = strategy.keep_probabilities(my_hands, opponent_hands)
    keep = strategy.pick_hand_to_keep(chances, rng)

    notes = []
    if my_hands[0] == my_hands[1]:
        notes.append(f"Both your hands are {NAMES[my_hands[0]]}, so it makes no difference which you keep.")
    elif 1 in chances:
        best, other = my_hands[chances.index(1)], my_hands[1 - chances.index(1)]
        notes.append(f"{NAMES[best]} never does worse than {NAMES[other]} here, so always keep it.")
    if opponent_hands[0] == opponent_hands[1]:
        notes.append(f"The opponent threw {NAMES[opponent_hands[0]]} twice, so that is what they will keep.")

    return Advice(my_hands, opponent_hands, chances, SIDES[keep], tuple(notes))


def load_image(path) -> np.ndarray:
    """Read a .jpg or .png as a BGR array. Unlike cv2.imread, handles any characters in the path."""
    import cv2

    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read an image from: {path}")
    return image


class HandReader:
    """Finds the four hands in an image. Safe to share between threads."""

    def __init__(self):
        # Neither model may run on two threads at once. They have a lock each so
        # that landmark readings can start while the YOLO model is still loading.
        self._landmark_lock = threading.Lock()
        self._yolo_lock = threading.Lock()
        self._landmarker = None
        self._model = None

    def warm_up(self) -> None:
        """Get the YOLO model ready in the background.

        Loading it and running it for the first time took about 18 seconds when
        measured, which would otherwise stall the first reading that needs it.
        """
        def work():
            try:
                self._yolo_hands(np.zeros((480, 640, 3), np.uint8), vision.MIN_CONFIDENCE)
            except Exception:
                pass  # whoever needs the model next gets the same error where it can be shown

        threading.Thread(target=work, daemon=True).start()

    def front_hands(self, image) -> list[HandDetection]:
        """Hands held upright facing the camera, found by the YOLO model alone."""
        return self._yolo_hands(image, vision.MIN_CONFIDENCE)

    def _yolo_hands(self, image, confidence: float) -> list[HandDetection]:
        with self._yolo_lock:
            if self._model is None:
                self._model = vision.load_model()
            return vision.detect_hands(self._model, image, confidence)

    def read(self, image, layout: str, detector: str = BOTH) -> Reading:
        """Find every hand in a BGR image and sort them by player for the given layout.

        `detector` is one of DETECTORS: which model finds the hands.
        """
        height, width = image.shape[:2]
        shrink = min(1.0, READ_SIZE / max(height, width))
        if shrink < 1:
            import cv2

            image = cv2.resize(image, (round(width * shrink), round(height * shrink)))

        mirrored = layout == MIRROR
        if mirrored:
            # Turn it the right way round for the models: on mirror images of the
            # labelled photos they read 15 of 20 correctly, against 20 of 20.
            image = np.ascontiguousarray(image[:, ::-1])
        read_as = LIVE if mirrored else layout

        if detector == TRAINED:
            hands = self._yolo_hands(image, vision.MIN_CONFIDENCE)
        else:
            hands = self._landmark_hands(image, read_as)
            if detector == BOTH:
                hands = self._fill_in(image, hands, read_as)
        if mirrored:
            hands = [_mirrored(hand, image.shape[1]) for hand in hands]  # back to where they are in the mirror image
        if shrink < 1:
            hands = [_scaled(hand, 1 / shrink) for hand in hands]  # back to the original image's pixels

        try:
            return Reading(hands, assign_players(hands, (width, height), layout), "")
        except HandCountError as error:
            return Reading(hands, None, str(error))

    def _landmark_hands(self, image, layout: str) -> list[HandDetection]:
        size = (image.shape[1], image.shape[0])
        with self._landmark_lock:
            if self._landmarker is None:
                self._landmarker = landmarks.load_landmarker()

            found = landmarks.find_hands(self._landmarker, image)
            hands = vision.distinct_hands(found)
            if _hands_per_player(hands, size, layout) == {1: 2, 2: 2}:
                return hands  # the usual case, and the searches below would more than double the time

            # Look again at each player's part of the image, where the hands appear larger.
            for region in _player_regions(*size, layout):
                found += landmarks.find_hands(self._landmarker, image, region)
        return vision.distinct_hands(found)

    def _fill_in(self, image, hands: list[HandDetection], layout: str) -> list[HandDetection]:
        """Let the YOLO model supply hands the landmarks missed, up to two per player."""
        size = (image.shape[1], image.shape[0])
        missing = {player: 2 - count for player, count in _hands_per_player(hands, size, layout).items()}
        if max(missing.values()) <= 0:
            return hands

        hands = list(hands)
        extras = self._yolo_hands(image, FILL_IN_CONFIDENCE)
        for extra in sorted(extras, key=lambda hand: hand.confidence, reverse=True):
            player = player_of(extra, size, layout)
            if missing[player] > 0 and not any(vision.boxes_overlap(extra, hand) for hand in hands):
                hands.append(extra)
                missing[player] -= 1
        return hands


def _hands_per_player(hands, size, layout: str) -> dict[int, int]:
    return {player: sum(player_of(hand, size, layout) == player for hand in hands) for player in (1, 2)}


def _mirrored(hand: HandDetection, width: int) -> HandDetection:
    x1, y1, x2, y2 = hand.bounds
    return HandDetection((width - x2, y1, width - x1, y2), hand.gesture, hand.confidence)


def _scaled(hand: HandDetection, factor: float) -> HandDetection:
    return HandDetection(tuple(value * factor for value in hand.bounds), hand.gesture, hand.confidence)


def _player_regions(width: int, height: int, layout: str) -> list[tuple[int, int, int, int]]:
    near, far = 0.5 + ZONE_OVERLAP, 0.5 - ZONE_OVERLAP
    if layout in SIDE_BY_SIDE:
        return [(0, 0, round(width * near), height), (round(width * far), 0, width, height)]
    return [(0, 0, width, round(height * near)), (0, round(height * far), width, height)]
