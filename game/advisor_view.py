"""Drawing shared by the two advisor screens: the picture with hand boxes, and the advice panel."""

import pygame

from advisor import NAMES, SIDES, Advice, Reading
from game import art
from players import LIVE, SIDE_BY_SIDE, Table, player_of

PANEL = pygame.Rect(848, 92, 408, 608)
CARD_FILL = (46, 40, 78)


class ImageView:
    """Draws a BGR image fitted inside an area and maps image pixels to screen pixels."""

    def __init__(self, area: pygame.Rect):
        self.area = area
        self.rect = area.copy()  # where the image itself was last drawn
        self.scale = 1.0
        self._source = None
        self._surface = None

    def draw_frame(self, canvas) -> None:
        art.draw_panel(canvas, self.area.inflate(16, 16), art.INK, radius=20)

    def draw(self, canvas, image) -> None:
        self.draw_frame(canvas)
        if image is not self._source:
            height, width = image.shape[:2]
            self.scale = min(self.area.width / width, self.area.height / height)
            raw = pygame.image.frombuffer(image, (width, height), "BGR")
            self._surface = pygame.transform.smoothscale(raw, (round(width * self.scale), round(height * self.scale)))
            self._source = image
        self.rect = self._surface.get_rect(center=self.area.center)
        canvas.blit(self._surface, self.rect)

    def draw_message(self, canvas, lines: list[str]) -> None:
        """A heading and smaller lines in the middle of an empty view."""
        self.draw_frame(canvas)
        y = self.area.centery - 14 * len(lines) - 14
        art.draw_text(canvas, lines[0], 40, (self.area.centerx, y), color=art.YELLOW, anchor="midtop")
        for row, line in enumerate(lines[1:]):
            art.draw_text(canvas, line, 22, (self.area.centerx, y + 62 + row * 28), display=False, anchor="midtop")

    def box(self, bounds) -> pygame.Rect:
        x1, y1, x2, y2 = bounds
        return pygame.Rect(self.rect.x + x1 * self.scale, self.rect.y + y1 * self.scale,
                           (x2 - x1) * self.scale, (y2 - y1) * self.scale)


def _roles(table: Table | None) -> dict[int, tuple[int, str]]:
    """Each assigned hand's (player, side), looked up by the detection object."""
    if table is None:
        return {}
    return {
        id(table.p1_left): (1, "left"), id(table.p1_right): (1, "right"),
        id(table.p2_left): (2, "left"), id(table.p2_right): (2, "right"),
    }


def draw_player_tags(canvas, view: ImageView, layout: str) -> None:
    """Name each player's part of the picture: left and right halves live, bottom and top in a photo."""
    rect = view.rect
    if layout in SIDE_BY_SIDE:
        art.draw_dashed_line(canvas, art.WHITE, (rect.centerx, rect.top + 8), (rect.centerx, rect.bottom - 8))
        left_player = 1 if layout == LIVE else 2
        names = {1: "PLAYER 1 (YOU)", 2: "PLAYER 2 (OPPONENT)"}
        art.draw_text(canvas, names[left_player], 22, (rect.left + 10, rect.top + 8),
                      color=art.PLAYER_COLORS[left_player], outline=3)
        art.draw_text(canvas, names[3 - left_player], 22, (rect.right - 10, rect.top + 8),
                      color=art.PLAYER_COLORS[3 - left_player], outline=3, anchor="topright")
    else:
        art.draw_text(canvas, "P2 - Upside Down", 22, (rect.left + 10, rect.top + 8),
                      color=art.PLAYER_COLORS[2], outline=3)
        art.draw_text(canvas, "P1 - Upright", 22, (rect.left + 10, rect.bottom - 8),
                      color=art.PLAYER_COLORS[1], outline=3, anchor="bottomleft")


def draw_hand_boxes(canvas, view: ImageView, image_size, reading: Reading, layout: str,
                    advice: Advice | None = None) -> None:
    """Box and label every hand found, coloured by player, with keep/drop marks on Player 1's hands."""
    roles = _roles(reading.table)
    hands = []
    for hand in reading.hands:
        player, side = roles.get(id(hand), (player_of(hand, image_size, layout), None))
        verdict = None
        if advice is not None and player == 1 and side is not None:
            verdict = "keep" if side == advice.keep else "drop"
        hands.append((hand, view.box(hand.bounds), player, side, verdict))

    canvas.set_clip(view.rect)
    for hand, box, player, side, verdict in hands:
        if verdict == "drop":
            art.draw_panel(canvas, box, art.INK, alpha=120, radius=10)
        edge = {"keep": art.GREEN, "drop": art.RED}.get(verdict, art.PLAYER_COLORS[player])
        thickness = 6 if verdict else 3
        pygame.draw.rect(canvas, art.INK, box.inflate(4, 4), width=thickness + 4, border_radius=12)
        pygame.draw.rect(canvas, edge, box, width=thickness, border_radius=10)

    for hand, box, player, side, verdict in hands:
        if verdict is None:
            continue
        size = int(min(max(min(box.width, box.height) * 0.5, 36), 84))
        worded = box.height >= size + 44  # room for the word under the mark, inside the box
        mark = art.badge(verdict, size)
        canvas.blit(mark, mark.get_rect(center=(box.centerx, box.centery - (14 if worded else 0))))
        if worded:
            art.draw_text(canvas, verdict.upper(), 26, (box.centerx, box.centery - 14 + size // 2),
                          color=art.GREEN if verdict == "keep" else art.RED, outline=3, anchor="midtop")

    # Labels last, so no box or mark covers one. Sides are each player's own left and right.
    for hand, box, player, side, verdict in hands:
        label = f"{side.upper()}: {art.NAMES[hand.gesture]}" if side else art.NAMES[hand.gesture]
        art.draw_text(canvas, label, 20, (box.x, max(box.y - 2, view.rect.y + 30)),
                      color=art.PLAYER_COLORS[player], outline=3, anchor="bottomleft")
    canvas.set_clip(None)


def _chance_caption(chance) -> str:
    if chance == 1:
        return "always retain"
    if chance == 0:
        return "never retain"
    return f"retain {chance.numerator} time{'s' if chance.numerator != 1 else ''} in {chance.denominator}"


def draw_advice_panel(canvas, table: Table | None, advice: Advice | None, hint: str) -> None:
    """Player 1's two hands with their keep chances and the recommendation, then the opponent's hands."""
    art.draw_panel(canvas, PANEL, art.INK, alpha=150, radius=22)
    left = PANEL.x + 16
    art.draw_text(canvas, "YOUR HANDS  (PLAYER 1)", 26, (left, PANEL.y + 12), color=art.PLAYER_COLORS[1])

    for index, side in enumerate(SIDES):
        card = pygame.Rect(left + index * 196, PANEL.y + 50, 180, 236)
        verdict = None if advice is None else "keep" if side == advice.keep else "drop"
        art.draw_panel(canvas, card, CARD_FILL, radius=16)
        if verdict:
            pygame.draw.rect(canvas, art.GREEN if verdict == "keep" else art.RED, card,
                             width=5 if verdict == "keep" else 2, border_radius=16)

        art.draw_text(canvas, f"{side.upper()} HAND", 20, (card.centerx, card.y + 10), anchor="midtop")
        if table is None:
            art.draw_text(canvas, "?", 84, (card.centerx, card.y + 96), anchor="center", alpha=90)
            continue

        gesture = table.p1[index]
        art.draw_hand(canvas, gesture, (card.centerx, card.y + 92), 104,
                      alpha=110 if verdict == "drop" else 255, mirrored=index == 0)
        art.draw_text(canvas, art.NAMES[gesture], 22, (card.centerx, card.y + 146),
                      color=art.GESTURE_COLORS[gesture], anchor="midtop")
        if advice is not None:
            chance = advice.keep_probabilities[index]
            art.draw_text(canvas, f"{float(chance):.1%}", 34, (card.centerx, card.y + 172), anchor="midtop",
                          color=art.GREEN if verdict == "keep" else art.WHITE)
            art.draw_text(canvas, _chance_caption(chance), 18, (card.centerx, card.y + 214),
                          display=False, anchor="midtop")
            mark = art.badge(verdict, 44)
            canvas.blit(mark, mark.get_rect(center=(card.right - 26, card.y + 48)))

    y = PANEL.y + 300
    if advice is None:
        lines = art.wrap(hint, art.font(22, False), PANEL.width - 32)
    else:
        if advice.my_hands[0] == advice.my_hands[1]:
            headline = "KEEP EITHER HAND"
        else:
            headline = f"KEEP YOUR {advice.keep.upper()} HAND"
        art.draw_text(canvas, headline, 32, (PANEL.centerx, y), color=art.GREEN, outline=3, anchor="midtop")
        y += 50
        notes = advice.notes or ("This pick was drawn at random with the chances above, so the opponent cannot predict it.",)
        lines = [line for note in notes for line in art.wrap(note, art.font(20, False), PANEL.width - 32)]
    for line in lines[:6]:
        art.draw_text(canvas, line, 22 if advice is None else 20, (PANEL.centerx, y), display=False, anchor="midtop")
        y += 24

    art.draw_text(canvas, "OPPONENT  (PLAYER 2)", 24, (left, PANEL.bottom - 134), color=art.PLAYER_COLORS[2])
    for index, side in enumerate(SIDES):
        card = pygame.Rect(left + index * 196, PANEL.bottom - 98, 180, 82)
        art.draw_panel(canvas, card, CARD_FILL, radius=16)
        art.draw_text(canvas, f"{side.upper()} HAND", 18, (card.x + 84, card.y + 14))
        if table is None:
            art.draw_text(canvas, "?", 44, (card.x + 42, card.centery), anchor="center", alpha=90)
            continue
        gesture = table.p2[index]
        art.draw_hand(canvas, gesture, (card.x + 42, card.centery), 66, mirrored=index == 0)
        art.draw_text(canvas, art.NAMES[gesture], 22, (card.x + 84, card.y + 40), color=art.GESTURE_COLORS[gesture])


def describe(table: Table, advice: Advice) -> str:
    """The reading and advice as text, for the console."""
    mine, theirs = (", ".join(NAMES[hand] for hand in hands) for hands in (table.p1, table.p2))
    kept = NAMES[advice.my_hands[SIDES.index(advice.keep)]]
    lines = [
        f"Player 1 (left, right): {mine}  |  Player 2 (left, right): {theirs}",
        advice.summary,
        f"Recommendation: keep your {advice.keep} hand ({kept}), drop your {advice.drop} hand.",
        *advice.notes,
    ]
    return "\n".join(lines)
