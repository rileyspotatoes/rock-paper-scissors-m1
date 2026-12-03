"""Sprites, fonts and small drawing helpers for the game screen."""

import math
from functools import lru_cache
from pathlib import Path

import pygame

ASSETS = Path(__file__).resolve().parent / "assets"
SPRITE_FILES = {"R": "rock.png", "P": "paper.png", "S": "scissors.png"}
NAMES = {"R": "ROCK", "P": "PAPER", "S": "SCISSORS"}

INK = (24, 18, 43)
WHITE = (255, 255, 255)
YELLOW = (255, 211, 56)
GREEN = (88, 214, 120)
RED = (244, 84, 84)
GESTURE_COLORS = {"R": (255, 120, 73), "P": (92, 205, 255), "S": (116, 235, 150)}
PLAYER_COLORS = {1: (96, 178, 255), 2: (255, 112, 112)}  # the advised player in blue, the opponent in red


@lru_cache(maxsize=None)
def _sprite_source(gesture: str) -> pygame.Surface:
    return pygame.image.load(ASSETS / SPRITE_FILES[gesture]).convert_alpha()


@lru_cache(maxsize=None)
def hand_sprite(gesture: str, size: int, mirrored: bool = False) -> pygame.Surface:
    image = pygame.transform.smoothscale(_sprite_source(gesture), (size, size))
    return pygame.transform.flip(image, True, False) if mirrored else image


def draw_hand(surface, gesture, center, size, *, scale=1.0, angle=0.0, alpha=255, mirrored=False):
    image = hand_sprite(gesture, size, mirrored)
    if scale != 1.0 or angle:
        image = pygame.transform.rotozoom(image, angle, max(scale, 0.05))
    if alpha < 255:
        image = image.copy()
        image.set_alpha(alpha)
    surface.blit(image, image.get_rect(center=center))


@lru_cache(maxsize=None)
def font(size: int, display: bool = True) -> pygame.font.Font:
    """The chunky display face where the system has one, else pygame's default."""
    path = pygame.font.match_font("impact") if display else None
    return pygame.font.Font(path, size)


@lru_cache(maxsize=512)
def text(message: str, size: int, color=WHITE, outline: int = 0, display: bool = True) -> pygame.Surface:
    face = font(size, display)
    fill = face.render(message, True, color)
    if not outline:
        return fill

    edge = face.render(message, True, INK)
    width, height = fill.get_size()
    surface = pygame.Surface((width + 2 * outline, height + 2 * outline), pygame.SRCALPHA)
    for step in range(16):
        angle = step * math.tau / 16
        surface.blit(edge, (outline + round(outline * math.cos(angle)), outline + round(outline * math.sin(angle))))
    surface.blit(fill, (outline, outline))
    return surface


def draw_text(surface, message, size, position, *, color=WHITE, outline=0, display=True,
              anchor="topleft", scale=1.0, angle=0.0, alpha=255) -> pygame.Rect:
    image = text(message, size, color, outline, display)
    if scale != 1.0 or angle:
        image = pygame.transform.rotozoom(image, angle, max(scale, 0.05))
    if alpha < 255:
        image = image.copy()
        image.set_alpha(alpha)
    rect = image.get_rect(**{anchor: position})
    surface.blit(image, rect)
    return rect


def wrap(message: str, face: pygame.font.Font, width: int) -> list[str]:
    lines, line = [], ""
    for word in message.split():
        candidate = f"{line} {word}".strip()
        if line and face.size(candidate)[0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line] if line else lines


def pop(seconds: float, duration: float = 0.3) -> float:
    """Scale for something appearing: grows from 0, overshoots, settles at 1."""
    progress = min(seconds / duration, 1.0) - 1.0
    return 1.0 + 2.70158 * progress ** 3 + 1.70158 * progress ** 2


def fade(seconds: float, start: float, end: float) -> int:
    """Alpha that stays opaque until `start`, then fades to nothing by `end`."""
    return round(255 * min(max((end - seconds) / (end - start), 0.0), 1.0))


def draw_starburst(surface, center, radius, color, rotation=0.0, points=14) -> None:
    if radius < 4:
        return
    for size, shade in ((radius + 9, INK), (radius, color)):
        outline = []
        for step in range(points * 2):
            reach = size if step % 2 == 0 else size * 0.72
            angle = rotation + step * math.pi / points
            outline.append((center[0] + reach * math.cos(angle), center[1] + reach * math.sin(angle)))
        pygame.draw.polygon(surface, shade, outline)


def draw_panel(surface, rect, color, *, alpha=255, radius=18, border=0, border_color=INK) -> None:
    if alpha < 255:
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(layer, (*color, alpha), layer.get_rect(), border_radius=radius)
        surface.blit(layer, rect)
    else:
        pygame.draw.rect(surface, color, rect, border_radius=radius)
    if border:
        pygame.draw.rect(surface, border_color, rect, width=border, border_radius=radius)


@lru_cache(maxsize=None)
def badge(kind: str, size: int) -> pygame.Surface:
    """Round "keep" (green tick) or "drop" (red cross) marker."""
    big = size * 4  # drawn large and shrunk, for smooth edges
    surface = pygame.Surface((big, big), pygame.SRCALPHA)
    pygame.draw.circle(surface, INK, (big // 2, big // 2), big // 2)
    pygame.draw.circle(surface, GREEN if kind == "keep" else RED, (big // 2, big // 2), round(big * 0.42))

    if kind == "keep":
        strokes = [[(0.27, 0.53), (0.44, 0.69), (0.74, 0.34)]]
    else:
        strokes = [[(0.32, 0.32), (0.68, 0.68)], [(0.68, 0.32), (0.32, 0.68)]]
    for stroke in strokes:
        points = [(x * big, y * big) for x, y in stroke]
        pygame.draw.lines(surface, WHITE, False, points, round(big * 0.13))
        for point in points:  # round off the ends and corners
            pygame.draw.circle(surface, WHITE, point, round(big * 0.065))
    return pygame.transform.smoothscale(surface, (size, size))


def draw_button(surface, rect, label, *, color=YELLOW, enabled=True, hovered=False, size=28) -> None:
    fill = color if enabled else (92, 88, 112)
    if enabled and hovered:
        fill = _blend(fill, WHITE, 0.3)
    pygame.draw.rect(surface, INK, rect.move(0, 4), border_radius=14)  # drop shadow
    pygame.draw.rect(surface, fill, rect, border_radius=14)
    pygame.draw.rect(surface, INK, rect, width=3, border_radius=14)
    draw_text(surface, label, size, rect.center, color=INK if enabled else (150, 146, 170), anchor="center")


def draw_dashed_line(surface, color, start, end, width=3, dash=14, gap=10) -> None:
    """A dashed vertical or horizontal line."""
    (x1, y1), (x2, y2) = start, end
    length = max(abs(x2 - x1), abs(y2 - y1))
    for offset in range(0, length, dash + gap):
        a, b = offset / length, min(offset + dash, length) / length
        pygame.draw.line(surface, color, (x1 + (x2 - x1) * a, y1 + (y2 - y1) * a),
                         (x1 + (x2 - x1) * b, y1 + (y2 - y1) * b), width)


def _blend(first, second, amount):
    return tuple(round(a + (b - a) * amount) for a, b in zip(first, second))


def make_backdrop(size, top, bottom) -> pygame.Surface:
    """One-colour backdrop with the same dot pattern as make_background."""
    width, height = size
    surface = pygame.Surface(size)
    for y in range(height):
        pygame.draw.line(surface, _blend(top, bottom, y / height), (0, y), (width, y))
    surface.blit(_dots(size), (0, 0))
    return surface


def _dots(size) -> pygame.Surface:
    width, height = size
    dots = pygame.Surface(size, pygame.SRCALPHA)
    for row, y in enumerate(range(0, height + 44, 44)):
        for x in range(22 if row % 2 else 0, width + 44, 44):
            pygame.draw.circle(dots, (255, 255, 255, 16), (x, y), 7)
    return dots


def make_background(size, split: int) -> pygame.Surface:
    """Two-tone backdrop: warm computer side on the left, cool player side on the right."""
    width, height = size
    surface = pygame.Surface(size)
    for y in range(height):
        depth = y / height
        pygame.draw.line(surface, _blend((226, 62, 104), (104, 26, 86), depth), (0, y), (split, y))
        pygame.draw.line(surface, _blend((44, 96, 196), (22, 30, 92), depth), (split, y), (width, y))
    surface.blit(_dots(size), (0, 0))

    pygame.draw.line(surface, INK, (split, 0), (split, height), 8)
    return surface
