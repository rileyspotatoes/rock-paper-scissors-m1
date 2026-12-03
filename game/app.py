"""Game window: a bar of mode tabs over whichever screen is selected."""

import pygame

from advisor import HandReader
from game import HEIGHT, WIDTH, art
from game.camera import HandCamera
from game.cpu_game import CpuGame
from game.live import LiveAdvisor
from game.upload import UploadAdvisor

TABS = (("live", "LIVE ADVISOR"), ("upload", "UPLOAD PHOTO"), ("cpu", "VS CPU"))
TAB_RECTS = {name: pygame.Rect(670 + index * 154, 22, 148, 40) for index, (name, _) in enumerate(TABS)}
TAB_KEYS = {pygame.K_1: "live", pygame.K_2: "upload", pygame.K_3: "cpu"}


class App:
    def __init__(self, camera, reader):
        self.screens = {
            "live": LiveAdvisor(camera, reader),
            "upload": UploadAdvisor(camera, reader),
            "cpu": CpuGame(camera, reader),
        }
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.backdrop = art.make_backdrop((WIDTH, HEIGHT), (44, 52, 122), (20, 18, 54))
        self.mode = None
        self.switch_to("live")

    @property
    def screen(self):
        return self.screens[self.mode]

    def switch_to(self, mode: str) -> None:
        if mode != self.mode:
            self.mode = mode
            self.screen.enter()

    def handle_key(self, key) -> bool:
        """Returns False when the game should close."""
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key in TAB_KEYS:
            self.switch_to(TAB_KEYS[key])
        else:
            self.screen.handle_key(key)
        return True

    def handle_click(self, position) -> None:
        for name, rect in TAB_RECTS.items():
            if rect.collidepoint(position):
                self.switch_to(name)
                return
        self.screen.handle_click(position)

    def update(self, seconds: float) -> None:
        self.screen.update(seconds)

    def draw(self, window: pygame.Surface) -> None:
        if self.mode == "cpu":
            self.screen.draw(window)  # draws its own background, and shakes it on SHOOT
        else:
            self.canvas.blit(self.backdrop, (0, 0))
            art.draw_text(self.canvas, "MINUS ONE ADVISOR", 50, (26, 14), outline=5)
            self.screen.draw(self.canvas)
            window.blit(self.canvas, (0, 0))
        self._draw_tabs(window)

    def _draw_tabs(self, window) -> None:
        mouse = pygame.mouse.get_pos()
        for name, label in TABS:
            rect = TAB_RECTS[name]
            if name == self.mode:
                art.draw_panel(window, rect, art.YELLOW, radius=12, border=3)
                color = art.INK
            else:
                art.draw_panel(window, rect, art.INK, alpha=235 if rect.collidepoint(mouse) else 170, radius=12)
                color = art.WHITE
            art.draw_text(window, label, 20, rect.center, color=color, anchor="center")

    def close(self) -> None:
        self.screens["upload"].close()


def main() -> None:
    pygame.init()
    window = pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("Rock Paper Scissors Minus One")
    pygame.display.set_icon(art.hand_sprite("R", 64))

    camera = HandCamera()
    camera.start()
    reader = HandReader()
    reader.warm_up()
    app = App(camera, reader)
    clock = pygame.time.Clock()

    try:
        running = True
        while running:
            seconds = min(clock.tick(60) / 1000, 0.05)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = app.handle_key(event.key) and running
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    app.handle_click(event.pos)
            app.update(seconds)
            app.draw(window)
            pygame.display.flip()
    finally:
        app.close()
        camera.stop()
        pygame.quit()
