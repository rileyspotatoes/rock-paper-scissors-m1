"""Decide which detected hand belongs to which player, and confirm it over several frames."""

from dataclasses import dataclass

from vision import REQUIRED_STABLE_FRAMES, HandDetection

LIVE = "live"  # side-on camera: Player 1 in the left half of the frame, Player 2 in the right
MIRROR = "mirror"  # LIVE flipped left to right, as a webcam preview is: Player 1 in the right half
POV = "pov"  # photo taken by Player 1: their hands in the lower half, Player 2's in the upper
SIDE_BY_SIDE = (LIVE, MIRROR)  # layouts that split the players by the left and right halves


class HandCountError(ValueError):
    """The image does not show exactly two hands for each player."""


@dataclass(frozen=True)
class Table:
    """The four hands in play. Left and right mean each player's own left and right hand."""

    p1_left: HandDetection
    p1_right: HandDetection
    p2_left: HandDetection
    p2_right: HandDetection

    @property
    def p1(self) -> tuple[str, str]:
        """Player 1's gestures as (left hand, right hand)."""
        return self.p1_left.gesture, self.p1_right.gesture

    @property
    def p2(self) -> tuple[str, str]:
        """Player 2's gestures as (left hand, right hand)."""
        return self.p2_left.gesture, self.p2_right.gesture


def player_of(hand: HandDetection, image_size: tuple[int, int], layout: str) -> int:
    """1 or 2: whose half of the image the hand's centre is in."""
    width, height = image_size
    if layout in SIDE_BY_SIDE:
        on_left = hand.center_x < width / 2
        return 1 if on_left == (layout == LIVE) else 2
    return 1 if hand.center_y >= height / 2 else 2


def assign_players(hands: list[HandDetection], image_size: tuple[int, int], layout: str) -> Table:
    """Sort four detected hands into a Table, or raise HandCountError."""
    mine = [hand for hand in hands if player_of(hand, image_size, layout) == 1]
    theirs = [hand for hand in hands if player_of(hand, image_size, layout) == 2]

    if len(hands) != 4:
        raise HandCountError(f"Found {len(hands)} hand{'s' if len(hands) != 1 else ''}, need exactly 4.")
    if len(mine) != 2:
        sides = "left and right halves" if layout in SIDE_BY_SIDE else "bottom and top halves"
        raise HandCountError(
            f"Found {len(mine)} hands for Player 1 and {len(theirs)} for Player 2, need 2 each "
            f"(split by the {sides} of the image)."
        )

    if layout in SIDE_BY_SIDE:
        # Seen from the side, the far hand sits higher in the frame. Player 1
        # faces right, so their far hand is their left; Player 2's is their right.
        # Mirroring the picture moves hands sideways only, so the rule is the same.
        p1_left, p1_right = sorted(mine, key=lambda hand: hand.center_y)
        p2_right, p2_left = sorted(theirs, key=lambda hand: hand.center_y)
    else:
        # Player 2 faces the camera, so their right hand is on the image's left.
        p1_left, p1_right = sorted(mine, key=lambda hand: hand.center_x)
        p2_right, p2_left = sorted(theirs, key=lambda hand: hand.center_x)
    return Table(p1_left, p1_right, p2_left, p2_right)


class TableConsensus:
    """vision.GestureConfirmation for four hands: the same reading on consecutive frames."""

    def __init__(self):
        self.candidate: tuple[str, ...] | None = None
        self.stable_frames = 0

    def update(self, table: Table | None) -> bool:
        """Feed in one frame's Table (None if it had no clean reading). True once locked in."""
        if table is None:
            self.candidate = None
            self.stable_frames = 0
            return False

        reading = table.p1 + table.p2
        if reading == self.candidate:
            self.stable_frames += 1
        else:
            self.candidate = reading
            self.stable_frames = 1
        return self.stable_frames >= REQUIRED_STABLE_FRAMES
