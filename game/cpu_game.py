"""Human vs CPU screen: computer's hands on the left, the player's webcam on the right."""

import math
import random

import pygame

from game import HEIGHT, WIDTH, art
from game.round import BEAT, COUNTDOWN_WORDS, Match, Phase
from vision import REQUIRED_STABLE_SECONDS

SPLIT = 520  # x position where the computer's side ends and the player's begins
CENTER = (SPLIT, HEIGHT // 2)  # the rock/paper/scissors display sits on the dividing line
CAMERA_AREA = pygame.Rect(540, 112, 720, 405)
CPU_HAND_CENTERS = ((135, 330), (372, 330))
CPU_HAND_SIZE = 230
USER_SLOTS = (pygame.Rect(1048, 536, 100, 100), pygame.Rect(1160, 536, 100, 100))

RESULT_BANNERS = {
    -1: ("YOU WIN!", (96, 214, 118)),
    0: ("TIE!", art.YELLOW),
    1: ("CPU WINS!", (255, 92, 92)),
}


class CpuGame:
    def __init__(self, camera, reader):
        self.camera = camera
        self.reader = reader
        self.match = Match()
        self.time = 0.0
        self.frame = None  # newest webcam image, drawn as soon as it arrives
        self.snapshot = None  # newest hand detections, already fed to the match

        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.background = art.make_background((WIDTH, HEIGHT), SPLIT)
        self.flash = pygame.Surface((WIDTH, HEIGHT))
        self.flash.fill(art.WHITE)
        self._camera_image = None
        self._camera_image_source = None

    @property
    def camera_ready(self) -> bool:
        return self.snapshot is not None and self.camera.error is None

    def enter(self) -> None:
        """Called when this screen is switched to."""
        self.frame = None
        self.snapshot = None
        # The player faces the camera here, so show a mirror image and use the YOLO model.
        self.camera.watch(self.reader.front_hands, mirrored=True)

    def handle_key(self, key) -> None:
        if key in (pygame.K_SPACE, pygame.K_RETURN):
            if self.camera_ready and self.match.phase in (Phase.READY, Phase.RESULT):
                self.match.start_round()

    def handle_click(self, position) -> None:
        pass

    def update(self, seconds: float) -> None:
        self.time += seconds
        self.match.tick(seconds)
        self.frame = self.camera.frame()

        snapshot = self.camera.latest()
        if snapshot is not None and snapshot is not self.snapshot:
            self.snapshot = snapshot
            self.match.see(snapshot.result, snapshot.captured_at)

    def draw(self, screen: pygame.Surface) -> None:
        canvas = self.canvas
        canvas.blit(self.background, (0, 0))
        self._draw_scores(canvas)
        self._draw_cpu(canvas)
        self._draw_camera(canvas)
        self._draw_status(canvas)
        if self.camera_ready:
            self._draw_center(canvas)

        screen.fill(art.INK)
        screen.blit(canvas, self._shake())

    def _shake(self) -> tuple[float, float]:
        if self.match.phase is Phase.SHOOT and self.match.clock < 0.3:
            reach = 10 * (1 - self.match.clock / 0.3)
            return random.uniform(-reach, reach), random.uniform(-reach, reach)
        return 0, 0

    # ----- top of the screen -------------------------------------------------

    def _draw_scores(self, canvas) -> None:
        art.draw_text(canvas, "CPU", 60, (26, 18), outline=5)
        art.draw_text(canvas, str(self.match.cpu_score), 84, (SPLIT - 24, 4),
                      color=art.YELLOW, outline=6, anchor="topright")
        art.draw_text(canvas, str(self.match.user_score), 84, (SPLIT + 28, 4),
                      color=art.YELLOW, outline=6)
        art.draw_text(canvas, "YOU", 60, (WIDTH - 22, 18), outline=5, anchor="topright")

    # ----- left side: the computer -------------------------------------------

    def _draw_cpu(self, canvas) -> None:
        match = self.match
        revealed = match.phase in (Phase.SHOOT, Phase.MINUS_ONE, Phase.RESULT)

        for index, (x, y) in enumerate(CPU_HAND_CENTERS):
            gesture = match.cpu_hands[index] if revealed else "R"
            scale, angle, alpha, lift = 1.0, 0.0, 255, 0.0

            if match.phase is Phase.READY:
                lift = 8 * math.sin(self.time * 2.4 + index * 1.4)
            elif match.phase is Phase.COUNTDOWN:
                # Fists pump once per beat and land on each call.
                lift = 60 * math.sin(math.pi * (match.clock % BEAT) / BEAT)
            elif match.phase is Phase.SHOOT:
                scale = art.pop(match.clock)
            elif match.phase is Phase.MINUS_ONE:
                angle = 7 * math.sin(self.time * 8 + index * 2)
            elif gesture == match.cpu_keep:
                # The kept hand slides to the middle of the computer's side.
                settle = min(match.clock / 0.25, 1)
                x += (sum(cx for cx, _ in CPU_HAND_CENTERS) / 2 - x) * settle
                scale = 1 + 0.15 * settle
                art.draw_starburst(canvas, (x, y), 128, art.YELLOW, self.time * 0.8)
            else:
                # The dropped hand tumbles off the bottom of its side.
                lift = -900 * match.clock ** 2
                angle = (150 if index == 0 else -150) * match.clock
                alpha = art.fade(match.clock, 0.25, 0.7)

            if alpha == 0:
                continue
            art.draw_hand(canvas, gesture, (x, y - lift), CPU_HAND_SIZE,
                          scale=scale, angle=angle, alpha=alpha, mirrored=index == 0)
            if revealed:
                art.draw_text(canvas, art.NAMES[gesture], 34, (x, y - lift + 140), outline=3, alpha=alpha,
                              color=art.GESTURE_COLORS[gesture], anchor="midtop")

        self._draw_speech_bubble(canvas, self._cpu_line())

    def _cpu_line(self) -> str:
        if self.camera.error:
            return "I can't see anything!"
        if self.snapshot is None:
            return "Just warming up..."
        match = self.match
        if match.phase is Phase.RESULT:
            return f"I kept {art.NAMES[match.cpu_keep]}!"
        return {
            Phase.READY: "Ready when you are!",
            Phase.COUNTDOWN: "Here it comes...",
            Phase.SHOOT: "Show me two hands!",
            Phase.MINUS_ONE: "Hmm... which one do I keep?",
        }[match.phase]

    def _draw_speech_bubble(self, canvas, line: str) -> None:
        bubble = pygame.Rect(40, 566, SPLIT - 80, 68)
        tail = [(bubble.x + 70, bubble.y + 4), (bubble.x + 92, bubble.y - 30), (bubble.x + 118, bubble.y + 4)]
        art.draw_panel(canvas, bubble, art.WHITE, radius=22, border=4)
        pygame.draw.polygon(canvas, art.WHITE, tail)
        pygame.draw.lines(canvas, art.INK, False, tail, 4)
        art.draw_text(canvas, line, 26, bubble.center, color=art.INK, display=False, anchor="center")

    # ----- right side: the player --------------------------------------------

    def _draw_camera(self, canvas) -> None:
        area = CAMERA_AREA
        art.draw_panel(canvas, area.inflate(16, 16), art.INK, radius=20)

        if self.camera.error:
            lines = ["Camera problem"] + art.wrap(self.camera.error, art.font(22, False), area.width - 80)
            self._draw_camera_message(canvas, lines)
        elif self.frame is None:
            dots = "." * (1 + int(self.time * 2) % 3)
            self._draw_camera_message(canvas, ["Starting the camera" + dots, "Loading the hand recognition model"])
        else:
            self._draw_camera_view(canvas)

    def _draw_camera_message(self, canvas, lines: list[str]) -> None:
        y = CAMERA_AREA.centery - 14 * len(lines) - 14
        art.draw_text(canvas, lines[0], 40, (CAMERA_AREA.centerx, y), color=art.YELLOW, anchor="midtop")
        for row, line in enumerate(lines[1:]):
            art.draw_text(canvas, line, 22, (CAMERA_AREA.centerx, y + 62 + row * 28), display=False, anchor="midtop")

    def _draw_camera_view(self, canvas) -> None:
        frame = self.frame
        height, width = frame.shape[:2]
        if self._camera_image_source is not frame:
            scale = min(CAMERA_AREA.width / width, CAMERA_AREA.height / height)
            raw = pygame.image.frombuffer(frame, (width, height), "BGR")
            self._camera_image = pygame.transform.smoothscale(raw, (round(width * scale), round(height * scale)))
            self._camera_image_source = frame

        view = self._camera_image.get_rect(center=CAMERA_AREA.center)
        canvas.blit(self._camera_image, view)

        # Boxes come from the newest detection, which trails the picture slightly.
        scale = view.width / width
        canvas.set_clip(view)
        for hand in self.snapshot.result if self.snapshot else []:
            x1, y1, x2, y2 = hand.bounds
            box = pygame.Rect(view.x + x1 * scale, view.y + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale)
            color = art.GESTURE_COLORS[hand.gesture]
            pygame.draw.rect(canvas, art.INK, box.inflate(4, 4), width=7, border_radius=12)
            pygame.draw.rect(canvas, color, box, width=3, border_radius=10)
            label = f"{art.NAMES[hand.gesture]} {hand.confidence:.0%}"
            art.draw_text(canvas, label, 24, (box.x, max(box.y - 2, view.y + 34)),
                          color=color, outline=3, anchor="bottomleft")
        canvas.set_clip(None)

    def _status_lines(self) -> tuple[str, str]:
        match = self.match
        if self.camera.error:
            return "No camera", "Press ESC to quit"
        if self.snapshot is None:
            return "Loading...", "Hand recognition takes a few seconds to start"

        seen = len(self.snapshot.result)
        if match.phase is Phase.READY:
            return "Get both hands in view", "Press SPACE to play  |  ESC to quit"
        if match.phase is Phase.COUNTDOWN:
            return "Get ready...", "Throw two hands on SHOOT"
        if match.phase is Phase.SHOOT:
            return "Hold two hands still", f"Hands detected: {seen}/2"
        if match.phase is Phase.MINUS_ONE:
            choices = " or ".join(art.NAMES[hand] for hand in dict.fromkeys(match.user_hands))
            return "Minus one! Take a hand away", f"Keep {choices}  |  Hands detected: {seen}/1"
        return f"You kept {art.NAMES[match.user_keep]}", "Press SPACE for the next round  |  ESC to quit"

    def _draw_status(self, canvas) -> None:
        match = self.match
        headline, detail = self._status_lines()
        art.draw_text(canvas, headline, 36, (546, 530), outline=3)
        art.draw_text(canvas, detail, 22, (548, 628), display=False)

        if self.camera_ready and match.phase in (Phase.SHOOT, Phase.MINUS_ONE):
            for pip in range(8):
                center = (560 + pip * 34, 602)
                pygame.draw.circle(canvas, art.INK, center, 14)
                if match.stable_seconds >= REQUIRED_STABLE_SECONDS * (pip + 1) / 8:
                    pygame.draw.circle(canvas, art.YELLOW, center, 10)

        kept = match.user_hands.index(match.user_keep) if match.user_keep else None
        for index, slot in enumerate(USER_SLOTS):
            art.draw_panel(canvas, slot, art.INK, alpha=130, radius=18)
            if match.user_hands is None:
                art.draw_text(canvas, "?", 56, slot.center, anchor="center", alpha=110)
                continue
            dropped = kept is not None and index != kept
            art.draw_hand(canvas, match.user_hands[index], slot.center, 86,
                          alpha=70 if dropped else 255, mirrored=index == 0)
            if index == kept:
                pygame.draw.rect(canvas, art.YELLOW, slot, width=5, border_radius=18)
        art.draw_text(canvas, "YOUR HANDS", 22, (USER_SLOTS[0].left + 106, 644), outline=2, anchor="midtop")

    # ----- middle of the screen, drawn over both sides -----------------------

    def _draw_center(self, canvas) -> None:
        phase = self.match.phase
        if phase is Phase.READY:
            self._draw_start_prompt(canvas)
        elif phase is Phase.COUNTDOWN:
            self._draw_countdown(canvas)
        elif phase is Phase.SHOOT:
            self._draw_shout(canvas, "SHOOT!", 116, art.YELLOW, (255, 94, 58), 165, hold=0.55)
            if self.match.clock < 0.18:
                self.flash.set_alpha(round(170 * (1 - self.match.clock / 0.18)))
                canvas.blit(self.flash, (0, 0))
        elif phase is Phase.MINUS_ONE:
            self._draw_shout(canvas, "MINUS ONE!", 76, art.WHITE, (150, 96, 255), 155, hold=0.8)
        else:
            self._draw_result(canvas)

    def _draw_start_prompt(self, canvas) -> None:
        # Sits low so the player can still line both hands up in the webcam view.
        plate = pygame.Rect(0, 0, 360, 60)
        plate.center = (CENTER[0], 474)
        art.draw_panel(canvas, plate, art.INK, alpha=225, radius=30)
        for gesture, x, mirrored in (("R", plate.left, True), ("S", plate.right, False)):
            bob = 6 * math.sin(self.time * 4 + x)
            art.draw_hand(canvas, gesture, (x, plate.centery - 6 + bob), 72, mirrored=mirrored)
        art.draw_text(canvas, "PRESS SPACE TO PLAY", 32, plate.center, color=art.YELLOW, outline=3,
                      anchor="center", scale=1 + 0.05 * math.sin(self.time * 5))
        if self.match.notice:
            art.draw_text(canvas, self.match.notice, 26, (plate.centerx, plate.top - 10),
                          color=(255, 150, 150), outline=3, anchor="midbottom")

    def _draw_countdown(self, canvas) -> None:
        cx, cy = CENTER
        index = min(int(self.match.clock / BEAT), len(COUNTDOWN_WORDS) - 1)
        since_call = self.match.clock - index * BEAT
        gesture = "RPS"[index]
        tilt = 8 if index % 2 else -8
        grow = art.pop(since_call, 0.22)
        slam = 45 * (1 - min(since_call / 0.18, 1)) ** 2  # the hand drops in from above

        art.draw_starburst(canvas, (cx, cy - 25), 130 * grow, art.GESTURE_COLORS[gesture], self.time * 0.9 + index)
        art.draw_hand(canvas, gesture, (cx, cy - 38 - slam), 160, scale=grow, angle=tilt)
        art.draw_text(canvas, COUNTDOWN_WORDS[index], 76, (cx, cy + 92), outline=6,
                      anchor="center", scale=grow, angle=-tilt / 2)

    def _draw_shout(self, canvas, word, size, color, burst_color, radius, hold) -> None:
        """A word that bursts in, then clears out of the way of the webcam."""
        clock = self.match.clock
        alpha = art.fade(clock, hold, hold + 0.3)
        if alpha == 0:
            return
        grow = art.pop(clock, 0.25)
        art.draw_starburst(canvas, CENTER, radius * grow * alpha / 255, burst_color, self.time * 1.2)
        art.draw_text(canvas, word, size, CENTER, color=color, outline=7, anchor="center",
                      scale=grow, angle=4 * math.sin(self.time * 18), alpha=alpha)

    def _draw_result(self, canvas) -> None:
        match = self.match
        cx, cy = CENTER
        title, color = RESULT_BANNERS[match.outcome]
        grow = art.pop(match.clock, 0.3)

        art.draw_starburst(canvas, (cx, cy - 25), 115 * grow, color, self.time * 0.6)
        art.draw_text(canvas, title, 76, (cx, cy - 34), outline=6, anchor="center",
                      scale=grow, angle=3 * math.sin(self.time * 3))

        if match.clock < 0.3:
            return
        if match.outcome == 0:
            summary = f"Both kept {art.NAMES[match.user_keep]}"
        else:
            winner, loser = (match.cpu_keep, match.user_keep) if match.outcome > 0 else (match.user_keep, match.cpu_keep)
            summary = f"{art.NAMES[winner]} beats {art.NAMES[loser]}"
        art.draw_text(canvas, summary, 28, (cx, cy + 24), outline=3, anchor="center")
