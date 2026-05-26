"""
gesture_keyboard.py
===================
Gesture-based virtual keyboard.

Layout: QWERTY displayed on screen.
Selection: hover index finger tip over a key (dwell-select).
Backspace / Space / Enter are supported.
Output text is accumulated in self.typed_text.
"""

import cv2
import numpy as np
import time
from typing import Optional


# Full keyboard layout rows
KEYBOARD_ROWS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),
    ["SPACE", "BACK", "ENTER"],
]

# Key dims
KEY_W, KEY_H = 60, 55
MARGIN        = 6


class GestureKeyboard:
    """
    Renders and manages an on-screen gesture keyboard.

    Parameters
    ----------
    hand_tracker : HandTracker
        Shared tracker.
    origin : tuple
        (x, y) top-left of the keyboard in the frame.
    dwell_frames : int
        Number of frames to hover before selecting a key.
    """

    def __init__(self, hand_tracker, origin=(60, 200), dwell_frames=18):
        self.tracker       = hand_tracker
        self.origin        = origin
        self.dwell_frames  = dwell_frames

        self.typed_text: str = ""
        self._hover_key: Optional[str] = None
        self._dwell_count: int = 0
        self._last_press_time: float = 0.0
        self._keys = self._build_key_rects()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """Draw keyboard and process hover gesture."""
        self._draw_keyboard(frame)
        self._draw_text_box(frame)

        if not hands:
            self._hover_key = None
            self._dwell_count = 0
            return frame

        hand = hands[0]
        fingers = self.tracker.fingers_up(hand)

        # Only single index-finger pointing
        if fingers[1] == 1 and fingers[0] == 0 and sum(fingers[2:]) == 0:
            tip_x, tip_y = hand.lm_pixels[self.tracker.INDEX_TIP]
            self._process_hover(frame, tip_x, tip_y)
        else:
            self._hover_key = None
            self._dwell_count = 0

        return frame

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_key_rects(self) -> dict:
        """Build dict of key_label → (x1, y1, x2, y2)."""
        ox, oy = self.origin
        rects = {}
        for row_idx, row in enumerate(KEYBOARD_ROWS):
            indent = row_idx * (KEY_W // 3)
            for col_idx, key in enumerate(row):
                w = KEY_W * 3 if key in ("SPACE",) else KEY_W
                x1 = ox + indent + col_idx * (KEY_W + MARGIN)
                y1 = oy + row_idx * (KEY_H + MARGIN)
                x2 = x1 + w
                y2 = y1 + KEY_H
                rects[key] = (x1, y1, x2, y2)
        return rects

    def _draw_keyboard(self, frame: np.ndarray):
        for key, (x1, y1, x2, y2) in self._keys.items():
            # Glass-like key background
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (30, 30, 50), cv2.FILLED)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            # Border
            is_hover = (key == self._hover_key)
            border = (0, 230, 255) if is_hover else (80, 80, 120)
            thickness = 2 if is_hover else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, thickness)

            # Dwell ring
            if is_hover and self._dwell_count > 0:
                angle = int(360 * self._dwell_count / self.dwell_frames)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.ellipse(frame, (cx, cy), (KEY_W // 2 - 4, KEY_H // 2 - 4),
                            -90, 0, angle, (0, 255, 255), 2)

            # Key label
            label = key if len(key) <= 2 else key[:3]
            font_scale = 0.45 if len(key) > 2 else 0.55
            tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
            cx = (x1 + x2) // 2 - tw // 2
            cy = (y1 + y2) // 2 + th // 2
            cv2.putText(frame, label, (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (220, 220, 255) if is_hover else (160, 160, 200), 1)

    def _draw_text_box(self, frame: np.ndarray):
        ox, oy = self.origin
        box_y  = oy - 55
        box_x  = ox

        # Background
        cv2.rectangle(frame, (box_x, box_y), (box_x + 620, box_y + 42),
                      (15, 15, 30), cv2.FILLED)
        cv2.rectangle(frame, (box_x, box_y), (box_x + 620, box_y + 42),
                      (0, 180, 255), 1)

        # Cursor blink
        display = self.typed_text + ("|" if int(time.time() * 2) % 2 == 0 else " ")
        cv2.putText(frame, display[-50:], (box_x + 8, box_y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 1)

        cv2.putText(frame, "AIR KEYBOARD", (box_x, box_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 180, 255), 1)

    def _process_hover(self, frame, tip_x, tip_y):
        cv2.circle(frame, (tip_x, tip_y), 10, (0, 255, 255), 2)

        for key, (x1, y1, x2, y2) in self._keys.items():
            if x1 <= tip_x <= x2 and y1 <= tip_y <= y2:
                if self._hover_key == key:
                    self._dwell_count += 1
                else:
                    self._hover_key  = key
                    self._dwell_count = 0

                if self._dwell_count >= self.dwell_frames:
                    self._press_key(key)
                    self._dwell_count = 0
                return

        self._hover_key  = None
        self._dwell_count = 0

    def _press_key(self, key: str):
        # Debounce
        now = time.time()
        if now - self._last_press_time < 0.4:
            return
        self._last_press_time = now

        if key == "BACK":
            self.typed_text = self.typed_text[:-1]
        elif key == "SPACE":
            self.typed_text += " "
        elif key == "ENTER":
            self.typed_text += "\n"
        else:
            self.typed_text += key

        print(f"[GestureKeyboard] Key pressed: {key!r}")
