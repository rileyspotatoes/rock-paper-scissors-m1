"""Upload advisor screen: load a photo taken by Player 1, find the four hands, then advise."""

import subprocess
import sys
import threading
from pathlib import Path

import pygame

from advisor import BOTH, advise, load_image
from game import art
from game.advisor_view import ImageView, describe, draw_advice_panel, draw_hand_boxes, draw_player_tags
from players import POV

VIEW_AREA = pygame.Rect(24, 92, 800, 520)
UPLOAD_BUTTON = pygame.Rect(24, 634, 220, 54)
ANALYZE_BUTTON = pygame.Rect(260, 634, 180, 54)
MESSAGE_AREA = pygame.Rect(460, 636, 364, 78)
ERROR_COLOR = (255, 150, 150)

_DIALOG = """
import tkinter, tkinter.filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
print(tkinter.filedialog.askopenfilename(
    title="Choose a photo of all four hands",
    filetypes=[("Images", "*.jpg *.jpeg *.png")],
))
"""


class FilePicker:
    """tkinter's askopenfilename in a process of its own, so the pygame window never freezes."""

    def __init__(self):
        self._process = None

    @property
    def showing(self) -> bool:
        return self._process is not None

    def show(self) -> None:
        if self._process is None:
            self._process = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-c", _DIALOG],
                stdout=subprocess.PIPE, text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def poll(self) -> str | None:
        """The chosen path once the dialog has closed ("" if cancelled), otherwise None."""
        if self._process is None or self._process.poll() is None:
            return None
        path = self._process.stdout.read().strip()
        self._process = None
        return path

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process = None


class UploadAdvisor:
    def __init__(self, camera, reader):
        self.camera = camera
        self.reader = reader
        self.view = ImageView(VIEW_AREA)
        self.picker = FilePicker()
        self.image = None
        self.reading = None
        self.advice = None
        self.analyzing = False
        self.message = "Upload a .jpg or .png, then press Analyze."
        self.failed = False  # whether the message reports a problem
        self._finished = None  # (image, reading, error) handed over by the analysis thread

    def enter(self) -> None:
        """Called when this screen is switched to."""
        self.camera.pause()

    def close(self) -> None:
        self.picker.close()

    def handle_key(self, key) -> None:
        if key == pygame.K_u:
            self.picker.show()
        elif key in (pygame.K_a, pygame.K_SPACE, pygame.K_RETURN):
            self.analyze()

    def handle_click(self, position) -> None:
        if UPLOAD_BUTTON.collidepoint(position):
            self.picker.show()
        elif ANALYZE_BUTTON.collidepoint(position):
            self.analyze()

    def load(self, path) -> None:
        """Show the image at `path`, replacing any earlier photo and its analysis."""
        try:
            self.image = load_image(path)
        except (OSError, ValueError) as error:
            self._report(f"Could not open that file: {error}", failed=True)
            return
        self.reading = None
        self.advice = None
        self._report(f"{Path(path).name} loaded. Press Analyze.")

    def analyze(self) -> None:
        if self.image is None or self.analyzing:
            return
        image = self.image

        def work():
            try:
                # MediaPipe's landmarks first, then our trained model for any hands they missed.
                self._finished = (image, self.reader.read(image, POV, BOTH), None)
            except Exception as error:
                self._finished = (image, None, str(error))

        self.analyzing = True
        self._report("Analyzing...")
        threading.Thread(target=work, daemon=True).start()

    def update(self, seconds: float) -> None:
        path = self.picker.poll()
        if path:
            self.load(path)

        if self._finished is not None:
            image, reading, error = self._finished
            self._finished = None
            self.analyzing = False
            if image is self.image:  # ignore a result for a photo that has since been replaced
                self._show_result(reading, error)

    def _show_result(self, reading, error) -> None:
        self.reading = reading
        self.advice = None
        if error is not None:
            self._report(f"Analysis failed: {error}", failed=True)
        elif reading.table is None:
            self._report(reading.problem, failed=True)
        else:
            self.advice = advise(reading.table.p1, reading.table.p2)
            self._report("Found all four hands.")
            print(describe(reading.table, self.advice))

    def _report(self, message: str, failed: bool = False) -> None:
        self.message = message
        self.failed = failed
        if failed:
            print(message)

    def draw(self, canvas) -> None:
        if self.image is None:
            self.view.draw_message(canvas, [
                "Upload a photo of all four hands",
                "Take it from your own point of view:",
                "your two hands at the bottom, the opponent's two at the top.",
            ])
        else:
            self.view.draw(canvas, self.image)
            draw_player_tags(canvas, self.view, POV)
            if self.reading is not None:
                size = (self.image.shape[1], self.image.shape[0])
                draw_hand_boxes(canvas, self.view, size, self.reading, POV, self.advice)

        mouse = pygame.mouse.get_pos()
        art.draw_button(canvas, UPLOAD_BUTTON, "UPLOAD IMAGE", enabled=not self.picker.showing,
                        hovered=UPLOAD_BUTTON.collidepoint(mouse))
        art.draw_button(canvas, ANALYZE_BUTTON, "ANALYZE", color=art.GREEN,
                        enabled=self.image is not None and not self.analyzing,
                        hovered=ANALYZE_BUTTON.collidepoint(mouse))

        message = "Choose a photo in the file window..." if self.picker.showing else self.message
        color = ERROR_COLOR if self.failed and not self.picker.showing else art.WHITE
        for index, line in enumerate(art.wrap(message, art.font(22, False), MESSAGE_AREA.width)[:3]):
            art.draw_text(canvas, line, 22, (MESSAGE_AREA.x, MESSAGE_AREA.y + index * 26), color=color, display=False)

        table = self.reading.table if self.reading else None
        draw_advice_panel(canvas, table if self.advice else None, self.advice,
                          "The advice appears here once a photo has been analyzed.")
