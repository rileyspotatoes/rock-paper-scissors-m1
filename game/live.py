"""Live advisor screen: watch four hands on the webcam, lock in a stable reading, then advise Player 1."""

import pygame

from advisor import TRAINED, advise
from game import art
from game.advisor_view import ImageView, describe, draw_advice_panel, draw_hand_boxes, draw_player_tags
from players import MIRROR, TableConsensus
from vision import REQUIRED_STABLE_SECONDS

VIEW_AREA = pygame.Rect(24, 92, 800, 450)
NEXT_BUTTON = pygame.Rect(604, 634, 220, 54)


class LiveAdvisor:
    def __init__(self, camera, reader):
        self.camera = camera
        self.reader = reader
        self.view = ImageView(VIEW_AREA)
        self.time = 0.0
        self.consensus = TableConsensus()
        self.frame = None  # newest webcam image, drawn as soon as it arrives
        self.snapshot = None  # newest reading, already fed to the consensus
        self.locked = None  # the snapshot that completed the consensus, kept on screen
        self.advice = None

    def enter(self) -> None:
        """Called when this screen is switched to."""
        if self.locked is not None:
            self.camera.pause()
        else:
            self.restart()

    def restart(self) -> None:
        """Drop any locked reading and watch the webcam for a new one."""
        self.locked = None
        self.advice = None
        self.consensus = TableConsensus()
        self.frame = None
        self.snapshot = None
        # Shown as a mirror image, like any webcam preview. Player 1 is still whoever
        # is on the camera's left, which is the right-hand side of the picture.
        # Hands are read by our trained model alone.
        self.camera.watch(lambda frame: self.reader.read(frame, MIRROR, TRAINED), mirrored=True)

    def next_round(self) -> None:
        if self.locked is not None:
            self.restart()

    def handle_key(self, key) -> None:
        if key in (pygame.K_SPACE, pygame.K_RETURN):
            self.next_round()

    def handle_click(self, position) -> None:
        if NEXT_BUTTON.collidepoint(position):
            self.next_round()

    def update(self, seconds: float) -> None:
        self.time += seconds
        if self.locked is not None:
            return

        self.frame = self.camera.frame()
        snapshot = self.camera.latest()
        if snapshot is not None and snapshot is not self.snapshot:
            self.snapshot = snapshot
            table = snapshot.result.table
            if self.consensus.update(table, snapshot.captured_at):
                # Freeze the exact frame that completed the consensus.
                self.locked = snapshot
                self.advice = advise(table.p1, table.p2)
                self.camera.pause()
                print(describe(table, self.advice))

    def draw(self, canvas) -> None:
        shown = self.locked or self.snapshot
        self._draw_view(canvas, shown)
        self._draw_status(canvas)
        table = self.locked.result.table if self.locked else None
        draw_advice_panel(canvas, table, self.advice, "Hold all four hands still in view. The advice appears "
                          f"once the reading has stayed the same for {REQUIRED_STABLE_SECONDS:g} second.")

    def _draw_view(self, canvas, shown) -> None:
        image = self.locked.frame if self.locked else self.frame
        if self.camera.error and self.locked is None:
            lines = ["Camera problem"] + art.wrap(self.camera.error, art.font(22, False), VIEW_AREA.width - 80)
            self.view.draw_message(canvas, lines)
            return
        if image is None:
            dots = "." * (1 + int(self.time * 2) % 3)
            self.view.draw_message(canvas, ["Starting the camera" + dots, "Loading hand recognition"])
            return

        self.view.draw(canvas, image)
        rect = self.view.rect
        draw_player_tags(canvas, self.view, MIRROR)
        if shown is not None:
            size = (image.shape[1], image.shape[0])
            draw_hand_boxes(canvas, self.view, size, shown.result, MIRROR, self.advice)
        if self.locked is not None:
            art.draw_text(canvas, "SNAPSHOT", 24, (rect.centerx, rect.bottom - 8),
                          color=art.YELLOW, outline=3, anchor="midbottom")

    def _status_lines(self) -> tuple[str, str]:
        if self.locked is not None:
            return "Locked in!", "Press SPACE or Next round to go again."
        if self.camera.error:
            return "No camera", "Upload photo still works without a webcam."
        if self.snapshot is None:
            return "Loading...", "Hand recognition takes a few seconds to start."
        problem = self.snapshot.result.problem
        return (f"Stability: {self.consensus.stable_seconds:.1f}/{REQUIRED_STABLE_SECONDS:g} s",
                problem or "All four hands found. Hold them still.")

    def _draw_status(self, canvas) -> None:
        headline, detail = self._status_lines()
        row = art.draw_text(canvas, headline, 34, (30, 560), outline=3)
        if self.locked is None and self.snapshot is not None and not self.camera.error:
            for pip in range(8):
                center = (row.right + 30 + pip * 34, row.centery)
                pygame.draw.circle(canvas, art.INK, center, 14)
                if self.consensus.stable_seconds >= REQUIRED_STABLE_SECONDS * (pip + 1) / 8:
                    pygame.draw.circle(canvas, art.YELLOW, center, 10)

        for index, line in enumerate(art.wrap(detail, art.font(22, False), 550)[:3]):
            art.draw_text(canvas, line, 22, (32, 616 + index * 26), display=False)

        art.draw_button(canvas, NEXT_BUTTON, "NEXT ROUND", enabled=self.locked is not None,
                        hovered=NEXT_BUTTON.collidepoint(pygame.mouse.get_pos()))
