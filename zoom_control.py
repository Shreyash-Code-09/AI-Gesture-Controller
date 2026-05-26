"""
zoom_control.py
===============
Detects two-hand pinch gestures and reports a zoom level.

Both hands must be present.
Distance between index-finger tips maps to zoom factor.
"""

import cv2
import numpy as np


class ZoomController:
    """
    Tracks the distance between two index-finger tips and exports
    a normalised zoom factor in [0.5, 4.0].

    Parameters
    ----------
    hand_tracker : HandTracker
        Shared tracker instance.
    min_dist : float
        Pixel distance corresponding to max zoom-out.
    max_dist : float
        Pixel distance corresponding to max zoom-in.
    smoothing : int
        Smoothing window size.
    """

    ZOOM_MIN = 0.5
    ZOOM_MAX = 4.0

    def __init__(self, hand_tracker, min_dist=60, max_dist=500, smoothing=7):
        self.tracker    = hand_tracker
        self.min_dist   = min_dist
        self.max_dist   = max_dist
        self.smoothing  = smoothing
        self._history   = []
        self.zoom_level = 1.0          # publicly readable
        self._active    = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """
        Update zoom level from two-hand gesture and annotate frame.
        """
        self._active = False

        if len(hands) < 2:
            return frame

        # Require all fingers open on both hands (open-palm zoom)
        f0 = self.tracker.fingers_up(hands[0])
        f1 = self.tracker.fingers_up(hands[1])

        if sum(f0) < 4 or sum(f1) < 4:
            return frame

        dist = self.tracker.two_hand_distance(hands[0], hands[1])

        # Smooth
        self._history.append(dist)
        if len(self._history) > self.smoothing:
            self._history.pop(0)
        smooth = np.mean(self._history)

        self.zoom_level = float(
            np.interp(smooth, [self.min_dist, self.max_dist],
                      [self.ZOOM_MIN, self.ZOOM_MAX])
        )
        self._active = True

        # Annotate
        p1 = hands[0].lm_pixels[self.tracker.INDEX_TIP]
        p2 = hands[1].lm_pixels[self.tracker.INDEX_TIP]
        cv2.line(frame, p1, p2, (255, 165, 0), 2)

        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.circle(frame, mid, 10, (255, 165, 0), cv2.FILLED)

        label = f"ZOOM  {self.zoom_level:.2f}x"
        cv2.putText(
            frame,
            label,
            (mid[0] - 60, mid[1] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 165, 0),
            2,
        )

        # Draw zoom bar (top-right)
        self._draw_zoom_bar(frame)

        return frame

    @property
    def is_active(self) -> bool:
        """True when zoom gesture is currently being performed."""
        return self._active

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _draw_zoom_bar(self, frame: np.ndarray):
        h_frame, w_frame = frame.shape[:2]
        bar_w, bar_h = 20, 200
        x = w_frame - 60
        y = 100

        # Background
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h),
                      (30, 30, 30), cv2.FILLED)
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h),
                      (255, 165, 0), 1)

        # Fill
        fill_h = int(
            np.interp(self.zoom_level, [self.ZOOM_MIN, self.ZOOM_MAX],
                      [0, bar_h])
        )
        cv2.rectangle(
            frame,
            (x, y + bar_h - fill_h),
            (x + bar_w, y + bar_h),
            (255, 165, 0),
            cv2.FILLED,
        )

        cv2.putText(frame, "ZOOM", (x - 8, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)
        cv2.putText(frame, f"{self.zoom_level:.1f}x",
                    (x - 5, y + bar_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)
