"""
air_canvas.py
=============
Air Drawing System with:
- Smooth drawing via index finger
- Eraser mode (fist gesture)
- Brush size control (thumb+pinky distance)
- Screenshot gesture (all five fingers open)
- Clear canvas (closed fist held for 1 s)
- Pause drawing (middle + ring fingers down, others up)
- Save drawing
"""

import cv2
import numpy as np
import os
import time
from collections import deque
from datetime import datetime


class AirCanvas:
    """
    Manages the drawing canvas overlay.

    Parameters
    ----------
    frame_shape : tuple
        (height, width) of the camera frame.
    hand_tracker : HandTracker
        Shared tracker instance.
    color_picker : ColorPicker
        Shared color picker to read current color.
    save_dir : str
        Directory to save drawings.
    """

    ERASER_RADIUS = 40
    MIN_BRUSH = 2
    MAX_BRUSH = 30
    CLEAR_DWELL = 25          # frames fist must be held to clear

    def __init__(self, frame_shape, hand_tracker, color_picker, save_dir="assets"):
        h, w = frame_shape[:2]
        self.tracker      = hand_tracker
        self.color_picker = color_picker
        self.save_dir     = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Transparent canvas (BGRA)
        self.canvas: np.ndarray = np.zeros((h, w, 3), dtype=np.uint8)

        self.brush_size: int   = 8
        self.is_paused: bool   = False
        self._prev_point       = None
        self._clear_counter    = 0
        self._screenshot_taken = False

        # Smooth drawing buffer
        self._pts: deque = deque(maxlen=32)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """
        Update canvas from gestures and composite onto frame.
        Returns the final composited frame.
        """
        if hands:
            hand = hands[0]
            fingers = self.tracker.fingers_up(hand)

            # --- Gesture dispatch ---
            if self._is_screenshot_gesture(fingers):
                self._take_screenshot(frame)

            elif self._is_clear_gesture(fingers):
                self._clear_counter += 1
                if self._clear_counter >= self.CLEAR_DWELL:
                    self.clear_canvas()
                    self._clear_counter = 0
            else:
                self._clear_counter = 0

            if self._is_pause_gesture(fingers):
                self.is_paused = not self.is_paused
                self._prev_point = None
                time.sleep(0.35)   # debounce

            # Brush size via thumb ↔ pinky distance
            self._update_brush_size(hand, fingers)

            # Drawing / erasing
            if not self.is_paused:
                if self._is_eraser_gesture(fingers) or self.color_picker.is_eraser:
                    self._erase(hand)
                elif self._is_draw_gesture(fingers):
                    self._draw(hand)
                else:
                    self._prev_point = None

        else:
            self._prev_point = None
            self._clear_counter = 0

        # Composite canvas onto frame
        result = self._composite(frame)
        self._draw_hud(result)
        return result

    def save_drawing(self):
        """Save the current canvas as a PNG file."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.save_dir, f"drawing_{ts}.png")
        cv2.imwrite(path, self.canvas)
        print(f"[AirCanvas] Drawing saved → {path}")
        return path

    def clear_canvas(self):
        """Wipe the canvas."""
        self.canvas[:] = 0
        self._prev_point = None
        self._pts.clear()
        print("[AirCanvas] Canvas cleared.")

    # ------------------------------------------------------------------
    # Gesture predicates
    # ------------------------------------------------------------------

    @staticmethod
    def _is_draw_gesture(fingers) -> bool:
        """Only index finger up."""
        return fingers[1] == 1 and fingers[0] == 0 and sum(fingers[2:]) == 0

    @staticmethod
    def _is_eraser_gesture(fingers) -> bool:
        """Fist (all fingers curled)."""
        return sum(fingers) == 0

    @staticmethod
    def _is_pause_gesture(fingers) -> bool:
        """Index + middle up, others down."""
        return (fingers[1] == 1 and fingers[2] == 1
                and fingers[0] == 0 and fingers[3] == 0 and fingers[4] == 0)

    @staticmethod
    def _is_clear_gesture(fingers) -> bool:
        """Closed fist."""
        return sum(fingers) == 0

    @staticmethod
    def _is_screenshot_gesture(fingers) -> bool:
        """All five fingers open (open palm)."""
        return sum(fingers) == 5

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw(self, hand):
        tip = hand.lm_pixels[self.tracker.INDEX_TIP]
        self._pts.append(tip)

        color = self.color_picker.selected_color

        if self._prev_point:
            # Catmull-Rom-like smoothing: draw through buffered points
            cv2.line(
                self.canvas,
                self._prev_point,
                tip,
                color,
                self.brush_size,
                lineType=cv2.LINE_AA,
            )
            cv2.circle(self.canvas, tip, self.brush_size // 2, color, cv2.FILLED)

        self._prev_point = tip

    def _erase(self, hand):
        tip = hand.lm_pixels[self.tracker.INDEX_TIP]
        cv2.circle(self.canvas, tip, self.ERASER_RADIUS, (0, 0, 0), cv2.FILLED)
        self._prev_point = None

    def _update_brush_size(self, hand, fingers):
        """Thumb + pinky distance controls brush size (other fingers down)."""
        if fingers[0] == 1 and fingers[4] == 1 and sum(fingers[1:4]) == 0:
            dist, _, _ = self.tracker.distance(
                hand,
                self.tracker.THUMB_TIP,
                self.tracker.PINKY_TIP if hasattr(self.tracker, 'PINKY_TIP') else 20,
            )
            self.brush_size = int(
                np.interp(dist, [20, 200], [self.MIN_BRUSH, self.MAX_BRUSH])
            )

    # ------------------------------------------------------------------
    # Screenshot
    # ------------------------------------------------------------------

    def _take_screenshot(self, frame: np.ndarray):
        if not self._screenshot_taken:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.save_dir, f"screenshot_{ts}.png")
            cv2.imwrite(path, frame)
            print(f"[AirCanvas] Screenshot saved → {path}")
            self._screenshot_taken = True
        # Reset after gesture released (handled externally)

    # ------------------------------------------------------------------
    # Compositing & HUD
    # ------------------------------------------------------------------

    def _composite(self, frame: np.ndarray) -> np.ndarray:
        """Overlay canvas on frame using additive blending."""
        # Only blend non-black pixels of canvas
        mask = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        return cv2.add(bg, fg)

    def _draw_hud(self, frame: np.ndarray):
        h, w = frame.shape[:2]

        # Brush size indicator
        color = self.color_picker.selected_color
        cx, cy = w - 60, h - 60
        cv2.circle(frame, (cx, cy), self.brush_size, color, cv2.FILLED)
        cv2.circle(frame, (cx, cy), self.MAX_BRUSH + 2, (100, 100, 100), 1)
        cv2.putText(frame, "Brush", (cx - 22, cy + self.MAX_BRUSH + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Pause indicator
        if self.is_paused:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), cv2.FILLED)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            cv2.putText(frame, "PAUSED", (w // 2 - 80, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 3)
