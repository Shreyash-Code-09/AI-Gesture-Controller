"""
volume_control.py
=================
Controls system volume and screen brightness via hand gestures.

Volume  : Thumb ↔ Index distance on the RIGHT hand.
Brightness: Thumb ↔ Index distance on the LEFT hand.
"""

import cv2
import numpy as np
import platform

# Platform-specific volume back-ends
_SYSTEM = platform.system()

if _SYSTEM == "Windows":
    try:
        from ctypes import cast, POINTER
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        _PYCAW_OK = True
    except ImportError:
        _PYCAW_OK = False
else:
    _PYCAW_OK = False

try:
    import screen_brightness_control as sbc
    _SBC_OK = True
except ImportError:
    _SBC_OK = False


class VolumeController:
    """
    Maps thumb-index finger distance → system volume.

    Parameters
    ----------
    hand_tracker : HandTracker
        Shared tracker instance.
    min_dist : float
        Pixel distance that maps to minimum volume.
    max_dist : float
        Pixel distance that maps to maximum volume.
    smoothing : int
        Number of frames to average (reduces jitter).
    """

    BAR_X, BAR_Y, BAR_W, BAR_H = 50, 150, 35, 250

    def __init__(self, hand_tracker, min_dist=30, max_dist=220, smoothing=5):
        self.tracker    = hand_tracker
        self.min_dist   = min_dist
        self.max_dist   = max_dist
        self.smoothing  = smoothing
        self._history   = []
        self._vol_pct   = 50          # 0-100
        self._vol_bar   = 0           # pixel height for bar

        # Initialise pycaw on Windows
        self._volume_obj = None
        if _PYCAW_OK:
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._volume_obj = cast(interface, POINTER(IAudioEndpointVolume))
            self._vol_range  = self._volume_obj.GetVolumeRange()   # (min_dB, max_dB, step)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """
        Process hands, adjust volume if gesture detected, draw UI.
        Returns annotated frame.
        """
        right_hands = [h for h in hands if h.handedness == "Right"]

        if right_hands:
            hand = right_hands[0]
            fingers = self.tracker.fingers_up(hand)

            # Gesture: only thumb + index raised
            if fingers[0] == 1 and fingers[1] == 1 and sum(fingers[2:]) == 0:
                dist, p1, p2 = self.tracker.distance(
                    hand,
                    self.tracker.THUMB_TIP,
                    self.tracker.INDEX_TIP,
                )
                mid = self.tracker.midpoint(
                    hand,
                    self.tracker.THUMB_TIP,
                    self.tracker.INDEX_TIP,
                )

                # Smooth distance
                self._history.append(dist)
                if len(self._history) > self.smoothing:
                    self._history.pop(0)
                smooth_dist = np.mean(self._history)

                # Map to percentage
                self._vol_pct = int(
                    np.interp(smooth_dist, [self.min_dist, self.max_dist], [0, 100])
                )
                self._vol_bar = int(
                    np.interp(self._vol_pct, [0, 100], [self.BAR_H, 0])
                )

                self._set_volume(self._vol_pct)

                # Draw line between fingers
                cv2.line(frame, p1, p2, (0, 255, 170), 2)
                cv2.circle(frame, mid, 8, (0, 255, 0), cv2.FILLED)
                cv2.circle(frame, p1,  6, (255, 100, 0), cv2.FILLED)
                cv2.circle(frame, p2,  6, (255, 100, 0), cv2.FILLED)

        self._draw_volume_bar(frame)
        return frame

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _set_volume(self, pct: int):
        """Apply volume percentage to system audio."""
        if self._volume_obj and _PYCAW_OK:
            min_dB, max_dB, _ = self._vol_range
            vol_dB = np.interp(pct, [0, 100], [min_dB, max_dB])
            self._volume_obj.SetMasterVolumeLevel(vol_dB, None)
        # On Linux/Mac, fall back to a no-op (extend with 'amixer' / 'osascript')

    def _draw_volume_bar(self, frame: np.ndarray):
        """Draw the volume bar overlay on the left side of the frame."""
        x, y, w, h = self.BAR_X, self.BAR_Y, self.BAR_W, self.BAR_H

        # Background
        cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 30), cv2.FILLED)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 200), 1)

        # Fill level
        fill_y = y + self._vol_bar
        cv2.rectangle(
            frame,
            (x, fill_y),
            (x + w, y + h),
            (0, 220, 180),
            cv2.FILLED,
        )

        # Percentage text
        cv2.putText(
            frame,
            f"{self._vol_pct}%",
            (x - 5, y + h + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 180),
            1,
        )
        cv2.putText(
            frame,
            "VOL",
            (x + 3, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 200, 200),
            1,
        )


class BrightnessController:
    """
    Maps LEFT hand thumb-index distance → screen brightness.
    """

    BAR_X, BAR_Y, BAR_W, BAR_H = 100, 150, 35, 250

    def __init__(self, hand_tracker, min_dist=30, max_dist=220):
        self.tracker  = hand_tracker
        self.min_dist = min_dist
        self.max_dist = max_dist
        self._bright  = 50
        self._bar     = 0

    def update(self, frame: np.ndarray, hands: list) -> np.ndarray:
        left_hands = [h for h in hands if h.handedness == "Left"]

        if left_hands:
            hand = left_hands[0]
            fingers = self.tracker.fingers_up(hand)

            if fingers[0] == 1 and fingers[1] == 1 and sum(fingers[2:]) == 0:
                dist, p1, p2 = self.tracker.distance(
                    hand,
                    self.tracker.THUMB_TIP,
                    self.tracker.INDEX_TIP,
                )
                self._bright = int(
                    np.interp(dist, [self.min_dist, self.max_dist], [0, 100])
                )
                self._bar = int(
                    np.interp(self._bright, [0, 100], [self.BAR_H, 0])
                )

                if _SBC_OK:
                    try:
                        sbc.set_brightness(self._bright)
                    except Exception:
                        pass

                mid = self.tracker.midpoint(
                    hand, self.tracker.THUMB_TIP, self.tracker.INDEX_TIP
                )
                cv2.line(frame, p1, p2, (255, 220, 0), 2)
                cv2.circle(frame, mid, 8, (255, 200, 0), cv2.FILLED)

        self._draw_brightness_bar(frame)
        return frame

    def _draw_brightness_bar(self, frame: np.ndarray):
        x, y, w, h = self.BAR_X, self.BAR_Y, self.BAR_W, self.BAR_H
        cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 30), cv2.FILLED)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 0), 1)
        fill_y = y + self._bar
        cv2.rectangle(frame, (x, fill_y), (x + w, y + h), (220, 220, 0), cv2.FILLED)
        cv2.putText(
            frame,
            f"{self._bright}%",
            (x - 5, y + h + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 0),
            1,
        )
        cv2.putText(
            frame,
            "BRT",
            (x + 1, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 0),
            1,
        )
