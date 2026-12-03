"""Round flow for Rock-Paper-Scissors Minus One. No pygame or webcam in here."""

from enum import Enum, auto

from computer import choose_hand_to_keep, pick_hands, round_result
from vision import REQUIRED_STABLE_FRAMES, GestureConfirmation, HandDetection

BEAT = 0.65  # seconds per "rock", "paper", "scissors" call
COUNTDOWN_WORDS = ("ROCK", "PAPER", "SCISSORS")
SHOW_TIMEOUT = 8.0  # seconds allowed to show two hands after "shoot"
DROP_DELAY = 1.0  # camera is ignored this long while a hand is being pulled away
DROP_TIMEOUT = 10.0  # seconds allowed to get down to one hand


class Phase(Enum):
    READY = auto()  # waiting for the player to start a round
    COUNTDOWN = auto()  # rock... paper... scissors...
    SHOOT = auto()  # both sides show two hands
    MINUS_ONE = auto()  # both sides take one hand away
    RESULT = auto()


class SingleHandConfirmation:
    """vision.GestureConfirmation for the one hand left after "minus one"."""

    def __init__(self, allowed: list[str]):
        self.allowed = set(allowed)
        self.candidate: str | None = None
        self.stable_frames = 0

    def update(self, hands: list[HandDetection]) -> str | None:
        gesture = hands[0].gesture if len(hands) == 1 else None
        if gesture not in self.allowed:
            self.candidate = None
            self.stable_frames = 0
            return None

        if gesture == self.candidate:
            self.stable_frames += 1
        else:
            self.candidate = gesture
            self.stable_frames = 1

        if self.stable_frames >= REQUIRED_STABLE_FRAMES:
            return gesture
        return None


class Match:
    def __init__(self):
        self.phase = Phase.READY
        self.clock = 0.0  # seconds spent in the current phase
        self.notice = ""  # why the last round was called off, if it was
        self.cpu_score = 0
        self.user_score = 0

        self.cpu_hands: list[str] = []
        self.cpu_keep: str | None = None
        self.user_hands: list[str] | None = None
        self.user_keep: str | None = None
        self.outcome: int | None = None  # 1 computer wins, 0 tie, -1 player wins

        self._pair = GestureConfirmation()
        self._single = SingleHandConfirmation([])

    @property
    def stable_frames(self) -> int:
        """Progress towards the gesture confirmation the round is waiting on."""
        if self.phase is Phase.SHOOT:
            return self._pair.stable_frames
        if self.phase is Phase.MINUS_ONE:
            return self._single.stable_frames
        return 0

    def start_round(self) -> None:
        self.cpu_hands = pick_hands()
        self.cpu_keep = None
        self.user_hands = None
        self.user_keep = None
        self.outcome = None
        self.notice = ""
        self._enter(Phase.COUNTDOWN)

    def tick(self, seconds: float) -> None:
        self.clock += seconds
        if self.phase is Phase.COUNTDOWN and self.clock >= BEAT * len(COUNTDOWN_WORDS):
            self._pair = GestureConfirmation()
            self._enter(Phase.SHOOT)
        elif self.phase is Phase.SHOOT and self.clock >= SHOW_TIMEOUT:
            self._call_off("Too slow! I never saw two hands.")
        elif self.phase is Phase.MINUS_ONE and self.clock >= DROP_TIMEOUT:
            self._call_off("Too slow! You kept both hands up.")

    def see(self, hands: list[HandDetection]) -> None:
        """Feed in the hands found in one camera frame."""
        if self.phase is Phase.SHOOT:
            pair = self._pair.update(hands)
            if pair is not None:
                self.user_hands = pair
                # Locked in before the player drops a hand; only shown at the result.
                self.cpu_keep = choose_hand_to_keep(pair, self.cpu_hands)
                self._single = SingleHandConfirmation(pair)
                self._enter(Phase.MINUS_ONE)
        elif self.phase is Phase.MINUS_ONE and self.clock >= DROP_DELAY:
            kept = self._single.update(hands)
            if kept is not None:
                self.user_keep = kept
                self.outcome = round_result(kept, self.cpu_keep)
                if self.outcome > 0:
                    self.cpu_score += 1
                elif self.outcome < 0:
                    self.user_score += 1
                self._enter(Phase.RESULT)

    def _enter(self, phase: Phase) -> None:
        self.phase = phase
        self.clock = 0.0

    def _call_off(self, notice: str) -> None:
        self.notice = notice
        self._enter(Phase.READY)
