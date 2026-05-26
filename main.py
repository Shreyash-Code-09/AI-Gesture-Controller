"""
main.py
=======
AI Virtual Gesture Controller — Entry Point
==========================================

Modes (press key to switch):
  D – Air Drawing / Air Writing
  V – Volume & Brightness Control
  Z – Zoom Control
  K – Gesture Keyboard
  M – Mouse Control
  P – Media Controls
  S – Save current drawing
  Q – Quit

Run:
    python main.py
    python main.py --camera 1       # use camera index 1
    python main.py --width 1280 --height 720
"""

import cv2
import argparse
import sys

from hand_tracking    import HandTracker
from volume_control   import VolumeController, BrightnessController
from zoom_control     import ZoomController
from air_canvas       import AirCanvas
from color_picker     import ColorPicker
from gesture_keyboard import GestureKeyboard
from utils            import (
    FPSCounter,
    HUDRenderer,
    MouseController,
    MediaController,
)

# Try to get screen size for mouse control
try:
    import pyautogui
    SCREEN_W, SCREEN_H = pyautogui.size()
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1080


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="AI Virtual Gesture Controller")
    p.add_argument("--camera",  type=int, default=0,    help="Camera device index")
    p.add_argument("--width",   type=int, default=1280, help="Frame width")
    p.add_argument("--height",  type=int, default=720,  help="Frame height")
    p.add_argument("--fps",     type=int, default=30,   help="Target FPS")
    p.add_argument("--no-draw", action="store_true",    help="Disable landmark drawing")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # --- Camera setup ---
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS,          args.fps)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}")
        sys.exit(1)

    # Read actual resolution (may differ from requested)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera {args.camera} opened at {W}×{H}")

    # --- Module instantiation ---
    tracker     = HandTracker(
        max_hands=2,
        draw_landmarks=not args.no_draw,
    )
    color_picker  = ColorPicker(tracker)
    canvas        = AirCanvas((H, W), tracker, color_picker)
    volume_ctrl   = VolumeController(tracker)
    brightness    = BrightnessController(tracker)
    zoom_ctrl     = ZoomController(tracker)
    keyboard      = GestureKeyboard(tracker)
    mouse_ctrl    = MouseController((H, W), SCREEN_W, SCREEN_H, tracker)
    media_ctrl    = MediaController(tracker)
    fps_counter   = FPSCounter()
    hud           = HUDRenderer()

    MODE_KEYS = {
        ord('d'): "DRAW",
        ord('v'): "VOLUME",
        ord('z'): "ZOOM",
        ord('k'): "KEYBOARD",
        ord('m'): "MOUSE",
        ord('p'): "MEDIA",
    }

    print("\n=== AI Virtual Gesture Controller ===")
    print("  D – Drawing    V – Volume    Z – Zoom")
    print("  K – Keyboard   M – Mouse     P – Media")
    print("  S – Save       Q – Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame capture failed, retrying…")
            continue

        # Mirror for natural interaction
        frame = cv2.flip(frame, 1)

        # --- Hand tracking ---
        frame, hands = tracker.process(frame)

        # --- Mode-specific processing ---
        mode = hud.active_mode

        if mode == "DRAW":
            frame = color_picker.update(frame, hands)
            frame = canvas.update(frame, hands)

        elif mode == "VOLUME":
            frame = volume_ctrl.update(frame, hands)
            frame = brightness.update(frame, hands)

        elif mode == "ZOOM":
            frame = zoom_ctrl.update(frame, hands)

        elif mode == "KEYBOARD":
            frame = keyboard.update(frame, hands)

        elif mode == "MOUSE":
            frame = mouse_ctrl.update(frame, hands)

        elif mode == "MEDIA":
            frame = media_ctrl.update(frame, hands)

        # --- HUD & FPS ---
        fps = fps_counter.tick()
        fps_counter.draw(frame, fps)
        hud.draw(frame)

        # --- Display hand count ---
        cv2.putText(
            frame,
            f"Hands: {len(hands)}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 170),
            1,
        )

        cv2.imshow("AI Virtual Gesture Controller", frame)

        # --- Key handling ---
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("[INFO] Quit signal received.")
            break

        elif key in MODE_KEYS:
            hud.active_mode = MODE_KEYS[key]
            print(f"[INFO] Mode → {hud.active_mode}")

        elif key == ord('s'):
            path = canvas.save_drawing()
            hud.set_gesture(f"Saved!")

        elif key == ord('c'):
            canvas.clear_canvas()
            hud.set_gesture("Canvas Cleared")

    # --- Cleanup ---
    cap.release()
    tracker.release()
    cv2.destroyAllWindows()
    print("[INFO] Goodbye.")


if __name__ == "__main__":
    main()
