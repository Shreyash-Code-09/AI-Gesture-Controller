"""
color_picker.py
===============
Displays a color palette on screen.
The user hovers their index-finger tip over a swatch to select a color.
"""

import cv2
import numpy as np
from typing import Optional


# Color palette: (name, BGR)
PALETTE = [
    ("Red",    (0,   0,   255)),
    ("Blue",   (255, 0,   0  )),
    ("Green",  (0,   200, 0  )),
    ("Yellow", (0,   230, 230)),
    ("Black",  (0,   0,   0  )),
    ("White",  (255, 255, 255)),
    ("Purple", (180, 0,   180)),
    ("Eraser", (50,  50,  50 )),   # special – signals eraser mode
]


class ColorPicker:
    """
    Renders a horizontal color palette strip at the top of the frame.
    Updates the active color when the index-finger tip hovers over a swatch.

    Parameters
    ----------
    hand_tracker : HandTracker
        Shared tracker.
    swatch_w : int
        Width of each color swatch (px).
    swatch_h : int
        Height of each swatch (px).
    y_offset : int
        Y position of the top of the palette strip.
    """

    def __init__(
        self,
        hand_tracker,
        swatch_w: int = 60,
        swatch_h: int = 50,
        y_offset: int = 10,
    ):
        self.tracker   = hand_tracker
        self.swatch_w  = swatch_w
        self.swatch_h  = swatch_h
        self.y_offset  = y_offset

        self.selected_color: tuple = PALETTE[0][1]   # default Red
        self.selected_name: str    = PALETTE[0][0]
        self.is_eraser: bool       = False

        self._hover_idx: Optional[int] = None
        self._dwell_counter: int = 0
        self._dwell_thresh: int  = 12    # frames to dwell before selecting

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """
        Draw the palette on frame and detect selection gesture.
        Returns annotated frame.
        """
        self._draw_palette(frame)
        self._detect_selection(frame, hands)
        return frame

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _swatch_rect(self, idx: int) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) for swatch at index idx."""
        x1 = 10 + idx * (self.swatch_w + 5)
        y1 = self.y_offset
        x2 = x1 + self.swatch_w
        y2 = y1 + self.swatch_h
        return x1, y1, x2, y2

    def _draw_palette(self, frame: np.ndarray):
        for i, (name, color) in enumerate(PALETTE):
            x1, y1, x2, y2 = self._swatch_rect(i)

            # Shadow
            cv2.rectangle(frame, (x1 + 2, y1 + 2), (x2 + 2, y2 + 2),
                          (10, 10, 10), cv2.FILLED)
            # Swatch
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, cv2.FILLED)

            # Highlight if selected
            border_color = (0, 255, 255) if name == self.selected_name else (180, 180, 180)
            border_thick = 3             if name == self.selected_name else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, border_thick)

            # Label
            txt_color = (200, 200, 200) if color == (0, 0, 0) else (30, 30, 30)
            cv2.putText(
                frame, name,
                (x1 + 2, y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, txt_color, 1,
            )

            # Dwell progress ring if hovering
            if self._hover_idx == i and self._dwell_counter > 0:
                progress = int(360 * self._dwell_counter / self._dwell_thresh)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.ellipse(
                    frame, (cx, cy), (22, 22), -90, 0, progress,
                    (0, 255, 255), 2,
                )

    def _detect_selection(self, frame: np.ndarray, hands: list):
        if not hands:
            self._hover_idx = None
            self._dwell_counter = 0
            return

        hand = hands[0]
        fingers = self.tracker.fingers_up(hand)

        # Only index finger pointing up for palette selection
        if not (fingers[1] == 1 and fingers[0] == 0 and sum(fingers[2:]) == 0):
            self._hover_idx = None
            self._dwell_counter = 0
            return

        tip_x, tip_y = hand.lm_pixels[self.tracker.INDEX_TIP]

        for i, (name, color) in enumerate(PALETTE):
            x1, y1, x2, y2 = self._swatch_rect(i)
            if x1 <= tip_x <= x2 and y1 <= tip_y <= y2:
                if self._hover_idx == i:
                    self._dwell_counter += 1
                else:
                    self._hover_idx = i
                    self._dwell_counter = 0

                if self._dwell_counter >= self._dwell_thresh:
                    self.selected_name  = name
                    self.is_eraser      = (name == "Eraser")
                    self.selected_color = color
                    self._dwell_counter = 0   # reset after selection
                return

        self._hover_idx = None
        self._dwell_counter = 0
