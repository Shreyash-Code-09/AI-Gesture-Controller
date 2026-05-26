"""
hand_tracking.py
================
Core hand tracking module using MediaPipe.
Detects hand landmarks, gestures, and provides utility methods
for all other modules to consume.
"""

import cv2
import mediapipe as mp
import numpy as np
import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Hand:
    """Holds processed data for a single detected hand."""
    landmarks: list          # Raw (x,y,z) normalised landmarks
    lm_pixels: list          # (px, py) pixel-space landmarks
    handedness: str          # "Left" or "Right"
    bbox: tuple              # (x, y, w, h) bounding box in pixels
    center: tuple            # (cx, cy) bounding-box centre


# ---------------------------------------------------------------------------
# HandTracker
# ---------------------------------------------------------------------------

class HandTracker:
    """
    Wraps MediaPipe Hands and exposes high-level helpers:
    - landmark drawing
    - finger-state detection
    - distance / angle utilities
    """

    # Landmark indices (MediaPipe convention)
    WRIST        = 0
    THUMB_TIP    = 4
    INDEX_TIP    = 8
    MIDDLE_TIP   = 12
    RING_TIP     = 16
    PINKY_TIP    = 20
    INDEX_MCP    = 5
    MIDDLE_MCP   = 9

    # Finger tip & pip pairs used for up/down detection
    FINGER_TIPS  = [4, 8, 12, 16, 20]
    FINGER_PIPS  = [3, 6, 10, 14, 18]   # proximal interphalangeal joints

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.7,
        draw_landmarks: bool = True,
    ):
        self.draw_landmarks = draw_landmarks
        self._mp_hands = mp.solutions.hands
        self._mp_draw  = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        self.hands = self._mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

        # Custom drawing specs for a sleek look
        self._lm_spec = self._mp_draw.DrawingSpec(
            color=(0, 255, 170), thickness=2, circle_radius=4
        )
        self._conn_spec = self._mp_draw.DrawingSpec(
            color=(0, 200, 255), thickness=2
        )

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list[Hand]]:
        """
        Process a BGR frame and return (annotated_frame, list_of_Hand).
        The returned frame is always BGR.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True

        detected: list[Hand] = []

        if not results.multi_hand_landmarks:
            return frame, detected

        for idx, hand_lms in enumerate(results.multi_hand_landmarks):
            # Handedness label
            handedness = "Right"
            if results.multi_handedness:
                handedness = results.multi_handedness[idx].classification[0].label

            # Convert landmarks to pixel coords
            lm_pixels = []
            for lm in hand_lms.landmark:
                px, py = int(lm.x * w), int(lm.y * h)
                lm_pixels.append((px, py))

            # Bounding box
            xs = [p[0] for p in lm_pixels]
            ys = [p[1] for p in lm_pixels]
            x1, y1 = max(min(xs) - 20, 0), max(min(ys) - 20, 0)
            x2, y2 = min(max(xs) + 20, w), min(max(ys) + 20, h)
            bbox = (x1, y1, x2 - x1, y2 - y1)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)

            # Raw normalised landmarks
            raw_lms = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]

            hand = Hand(
                landmarks=raw_lms,
                lm_pixels=lm_pixels,
                handedness=handedness,
                bbox=bbox,
                center=center,
            )
            detected.append(hand)

            # Draw landmarks
            if self.draw_landmarks:
                self._mp_draw.draw_landmarks(
                    frame,
                    hand_lms,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._lm_spec,
                    self._conn_spec,
                )
                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x1 + bbox[2], y1 + bbox[3]),
                    (0, 255, 170),
                    1,
                )
                # Label handedness
                cv2.putText(
                    frame,
                    handedness,
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 170),
                    1,
                )

        return frame, detected

    # ------------------------------------------------------------------
    # Gesture helpers
    # ------------------------------------------------------------------

    def fingers_up(self, hand: Hand) -> list[int]:
        """
        Return list of 5 booleans (int 0/1): [thumb, index, middle, ring, pinky].
        1 = finger extended, 0 = finger curled.
        """
        lp = hand.lm_pixels
        fingers = []

        # Thumb – compare tip x to IP joint x (mirror for left hand)
        if hand.handedness == "Right":
            fingers.append(1 if lp[self.THUMB_TIP][0] < lp[3][0] else 0)
        else:
            fingers.append(1 if lp[self.THUMB_TIP][0] > lp[3][0] else 0)

        # Other four fingers – tip y above pip y means extended
        for tip, pip in zip(self.FINGER_TIPS[1:], self.FINGER_PIPS[1:]):
            fingers.append(1 if lp[tip][1] < lp[pip][1] else 0)

        return fingers

    def distance(self, hand: Hand, p1: int, p2: int) -> tuple[float, tuple, tuple]:
        """
        Euclidean pixel distance between two landmarks.
        Returns (dist, point1_px, point2_px).
        """
        x1, y1 = hand.lm_pixels[p1]
        x2, y2 = hand.lm_pixels[p2]
        dist = math.hypot(x2 - x1, y2 - y1)
        return dist, (x1, y1), (x2, y2)

    def midpoint(self, hand: Hand, p1: int, p2: int) -> tuple[int, int]:
        """Pixel midpoint between two landmarks."""
        x1, y1 = hand.lm_pixels[p1]
        x2, y2 = hand.lm_pixels[p2]
        return (x1 + x2) // 2, (y1 + y2) // 2

    def two_hand_distance(self, h1: Hand, h2: Hand) -> float:
        """
        Distance between the index-finger tips of two hands.
        Used for zoom gesture.
        """
        x1, y1 = h1.lm_pixels[self.INDEX_TIP]
        x2, y2 = h2.lm_pixels[self.INDEX_TIP]
        return math.hypot(x2 - x1, y2 - y1)

    def angle(self, hand: Hand, p1: int, p2: int, p3: int) -> float:
        """Angle at p2 formed by p1-p2-p3 in degrees."""
        a = np.array(hand.lm_pixels[p1])
        b = np.array(hand.lm_pixels[p2])
        c = np.array(hand.lm_pixels[p3])
        ba = a - b
        bc = c - b
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))

    def release(self):
        """Release MediaPipe resources."""
        self.hands.close()
