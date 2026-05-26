"""
utils.py
========
Shared utilities: FPS counter, HUD renderer, mouse controller,
media-key sender, and general helper functions.
"""

import cv2
import numpy as np
import time
import platform

_SYSTEM = platform.system()

try:
    import pyautogui
    pyautogui.FAILSAFE = False
    _PYAUTOGUI_OK = True
except ImportError:
    _PYAUTOGUI_OK = False


# ---------------------------------------------------------------------------
# FPS Counter
# ---------------------------------------------------------------------------

class FPSCounter:
    """Rolling-average FPS counter."""

    def __init__(self, avg_over: int = 30):
        self._times = []
        self._avg_over = avg_over
        self._last = time.time()

    def tick(self) -> float:
        now = time.time()
        self._times.append(now - self._last)
        self._last = now
        if len(self._times) > self._avg_over:
            self._times.pop(0)
        return 1.0 / (np.mean(self._times) + 1e-6)

    def draw(self, frame: np.ndarray, fps: float):
        cv2.putText(
            frame,
            f"FPS: {fps:.0f}",
            (frame.shape[1] - 110, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 170),
            2,
        )


# ---------------------------------------------------------------------------
# HUD Renderer
# ---------------------------------------------------------------------------

class HUDRenderer:
    """
    Draws mode labels, active gesture names, and a bottom status bar.
    """

    MODES = [
        "DRAW",
        "VOLUME",
        "ZOOM",
        "KEYBOARD",
        "MOUSE",
        "MEDIA",
    ]

    def __init__(self):
        self.active_mode: str     = "DRAW"
        self.gesture_label: str   = ""
        self._label_alpha: float  = 0.0

    def set_gesture(self, label: str):
        self.gesture_label = label
        self._label_alpha  = 1.0

    def draw(self, frame: np.ndarray):
        h, w = frame.shape[:2]

        # --- Top-right mode selector ---
        for i, mode in enumerate(self.MODES):
            is_active = (mode == self.active_mode)
            bg_color  = (0, 180, 130) if is_active else (20, 20, 30)
            txt_color = (255, 255, 255) if is_active else (120, 120, 140)

            y = 10 + i * 32
            x = w - 120

            cv2.rectangle(frame, (x, y), (w - 10, y + 25), bg_color, cv2.FILLED)
            cv2.putText(frame, mode, (x + 6, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_color, 1)

        # --- Bottom status bar ---
        bar_h = 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (10, 10, 20), cv2.FILLED)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        status = (
            f"Mode: {self.active_mode}  |  "
            f"[D]raw  [V]olume  [Z]oom  [K]eyboard  [M]ouse  [P]lay  "
            f"[S]ave  [Q]uit"
        )
        cv2.putText(frame, status, (10, h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 200, 220), 1)

        # --- Gesture flash label ---
        if self._label_alpha > 0:
            txt = self.gesture_label
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cx = (w - tw) // 2
            cy = h // 2 - 40
            color_val = int(255 * self._label_alpha)
            cv2.putText(frame, txt, (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, color_val, color_val), 2)
            self._label_alpha = max(0.0, self._label_alpha - 0.05)


# ---------------------------------------------------------------------------
# Mouse Controller
# ---------------------------------------------------------------------------

class MouseController:
    """
    Maps index-finger tip position in a reduced region to full screen.
    Pinch (thumb + index) = click.
    """

    FRAME_REDUCTION = 100   # px margin from edge

    def __init__(self, frame_shape, screen_w, screen_h, hand_tracker, smoothing=7):
        self.fh, self.fw  = frame_shape[:2]
        self.sw, self.sh  = screen_w, screen_h
        self.tracker      = hand_tracker
        self.smoothing    = smoothing
        self._hist_x: list = []
        self._hist_y: list = []
        self._clicked      = False

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        if not hands or not _PYAUTOGUI_OK:
            return frame

        hand = hands[0]
        fingers = self.tracker.fingers_up(hand)

        # Move: index only
        if fingers[1] == 1 and fingers[0] == 0 and sum(fingers[2:]) == 0:
            tip_x, tip_y = hand.lm_pixels[self.tracker.INDEX_TIP]
            r = self.FRAME_REDUCTION
            mx = int(np.interp(tip_x, [r, self.fw - r], [0, self.sw]))
            my = int(np.interp(tip_y, [r, self.fh - r], [0, self.sh]))

            self._hist_x.append(mx)
            self._hist_y.append(my)
            if len(self._hist_x) > self.smoothing:
                self._hist_x.pop(0)
                self._hist_y.pop(0)

            sx = int(np.mean(self._hist_x))
            sy = int(np.mean(self._hist_y))
            pyautogui.moveTo(sx, sy)

            cv2.circle(frame, (tip_x, tip_y), 10, (0, 150, 255), 2)
            self._clicked = False

        # Click: thumb + index close together
        elif fingers[0] == 1 and fingers[1] == 1 and sum(fingers[2:]) == 0:
            dist, _, _ = self.tracker.distance(
                hand, self.tracker.THUMB_TIP, self.tracker.INDEX_TIP
            )
            if dist < 35 and not self._clicked:
                pyautogui.click()
                self._clicked = True
                cv2.putText(frame, "CLICK", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        return frame


# ---------------------------------------------------------------------------
# Media Controller
# ---------------------------------------------------------------------------

class MediaController:
    """
    Sends media key presses via PyAutoGUI.
    Gesture → Action mapping:
      All 5 up           → play/pause
      Thumb only up      → previous track
      Pinky only up      → next track
    """

    def __init__(self, hand_tracker, cooldown: float = 1.0):
        self.tracker   = hand_tracker
        self.cooldown  = cooldown
        self._last_t   = 0.0

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        if not hands or not _PYAUTOGUI_OK:
            return frame

        now = time.time()
        if now - self._last_t < self.cooldown:
            return frame

        hand = hands[0]
        fingers = self.tracker.fingers_up(hand)
        action = None

        if sum(fingers) == 5:
            action = "playpause"
            pyautogui.press("playpause")
        elif fingers == [1, 0, 0, 0, 0]:
            action = "PREV"
            pyautogui.press("prevtrack")
        elif fingers == [0, 0, 0, 0, 1]:
            action = "NEXT"
            pyautogui.press("nexttrack")

        if action:
            self._last_t = now
            cv2.putText(frame, f"MEDIA: {action}", (50, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 0), 2)

        return frame


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def put_text_outlined(
    frame: np.ndarray,
    text: str,
    pos: tuple,
    scale: float = 0.6,
    color=(255, 255, 255),
    thickness: int = 1,
    outline_color=(0, 0, 0),
):
    """Draw text with a dark outline for legibility on any background."""
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, outline_color, thickness + 2)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness)


def blend_overlay(frame: np.ndarray, overlay: np.ndarray, alpha: float) -> np.ndarray:
    """Alpha-blend overlay onto frame in-place."""
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
