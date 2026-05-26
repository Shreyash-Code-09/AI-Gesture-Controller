# AI Virtual Gesture Controller

A real-time, modular hand-gesture control system built with Python, OpenCV, and MediaPipe.  
Control your system — volume, mouse, media, drawing canvas, and a virtual keyboard — using nothing but your hands in front of a webcam.

---

## Features at a Glance

| Feature | Gesture | Hand |
|---|---|---|
| Volume control | Thumb ↔ Index distance | Right |
| Brightness control | Thumb ↔ Index distance | Left |
| Zoom in / out | Two open palms, move apart/together | Both |
| Air drawing | Index finger only | Any |
| Erase | Closed fist | Any |
| Brush size | Thumb ↔ Pinky distance | Any |
| Color select | Hover index over palette swatch | Any |
| Pause drawing | Index + middle up | Any |
| Clear canvas | Closed fist (hold ~1 s) | Any |
| Screenshot | Open palm (all 5 up) | Any |
| Mouse move | Index finger only | Any |
| Mouse click | Thumb + index pinch | Any |
| Media play/pause | All 5 up | Any |
| Media prev/next | Thumb only / Pinky only | Any |
| Air keyboard | Index hover + dwell | Any |

---

## Project Structure

```
AI_Gesture_Controller/
├── main.py               ← Entry point; orchestrates all modules
├── hand_tracking.py      ← MediaPipe wrapper; Hand dataclass; gesture helpers
├── volume_control.py     ← Volume & brightness controllers
├── zoom_control.py       ← Two-hand zoom gesture
├── air_canvas.py         ← Drawing canvas, eraser, screenshot, brush
├── color_picker.py       ← On-screen palette; dwell-select color
├── gesture_keyboard.py   ← Virtual QWERTY keyboard
├── utils.py              ← FPS, HUD, mouse controller, media controller
├── requirements.txt
├── README.md
└── assets/               ← Saved drawings & screenshots appear here
```

---

## Installation

### Prerequisites
- Python **3.9 – 3.11** (MediaPipe does not yet support 3.12 fully)
- A working webcam
- Windows / macOS / Linux

### Step 1 — Clone / download the project

```bash
git clone https://github.com/yourname/AI_Gesture_Controller.git
cd AI_Gesture_Controller
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows users:** `pycaw` is required for real volume control.  
> **macOS users:** Volume/brightness control falls back to no-op; you can extend `volume_control.py` with `osascript`.  
> **Linux users:** Install `python3-pyautogui` via your package manager if pip install fails.

---

## Running the Application

```bash
python main.py
```

### Command-line options

```
python main.py --help

  --camera  INT    Camera device index (default: 0)
  --width   INT    Frame width  (default: 1280)
  --height  INT    Frame height (default: 720)
  --fps     INT    Target FPS   (default: 30)
  --no-draw        Disable landmark skeleton overlay
```

Examples:
```bash
python main.py --camera 1            # Use external webcam
python main.py --width 640 --height 480   # Lower resolution for speed
```

---

## Keyboard Shortcuts (while running)

| Key | Action |
|---|---|
| `D` | Switch to Draw mode |
| `V` | Switch to Volume / Brightness mode |
| `Z` | Switch to Zoom mode |
| `K` | Switch to Gesture Keyboard mode |
| `M` | Switch to Mouse Control mode |
| `P` | Switch to Media Control mode |
| `S` | Save current drawing |
| `C` | Clear canvas |
| `Q` | Quit |

---

## Gesture Reference

### Drawing Mode
- **Index finger only up** → draw
- **Fist** → erase
- **Index + middle up** → pause/resume drawing
- **Thumb + pinky, others down** → adjust brush size
- **All 5 fingers up** → screenshot
- **Fist held ~1 second** → clear canvas

### Color Selection (always visible at top)
- Point only your **index finger** at a color swatch
- Hold still for ~0.5 s to select (dwell-select)

### Volume (V mode — Right hand)
- Raise **thumb + index** only
- Move them **apart** → louder; **closer** → quieter

### Brightness (V mode — Left hand)
- Same pinch gesture on left hand

### Zoom (Z mode — both hands)
- Show both open palms
- Move hands **apart** → zoom in; **closer** → zoom out

### Mouse (M mode)
- **Index only** → move cursor
- **Thumb + index pinch** → left click

### Media (P mode)
- **All 5 up** → play / pause
- **Thumb only** → previous track
- **Pinky only** → next track

### Gesture Keyboard (K mode)
- Point **index finger** at any key
- Hold still ~0.6 s to press (dwell-select)

---

## Architecture Overview

```
main.py
  │
  ├── HandTracker          (hand_tracking.py)
  │     └─ wraps MediaPipe; outputs Hand objects
  │
  ├── ColorPicker          (color_picker.py)
  │     └─ on-screen palette; exports selected_color
  │
  ├── AirCanvas            (air_canvas.py)
  │     └─ reads ColorPicker; draws on np canvas; composites to frame
  │
  ├── VolumeController     (volume_control.py)
  │     └─ pycaw (Windows) or stub; draws volume bar
  │
  ├── BrightnessController (volume_control.py)
  │     └─ screen-brightness-control; draws brightness bar
  │
  ├── ZoomController       (zoom_control.py)
  │     └─ exports zoom_level float
  │
  ├── GestureKeyboard      (gesture_keyboard.py)
  │     └─ QWERTY overlay; dwell-select typing
  │
  ├── MouseController      (utils.py)
  │     └─ pyautogui; maps frame → screen coords
  │
  ├── MediaController      (utils.py)
  │     └─ pyautogui media keys
  │
  ├── FPSCounter           (utils.py)
  └── HUDRenderer          (utils.py)
```

All modules share a single `HandTracker` instance — no duplicate MediaPipe sessions.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: mediapipe` | `pip install mediapipe` inside venv |
| Camera not found | Try `--camera 1` or check `ls /dev/video*` on Linux |
| Volume not changing (Windows) | Run as Administrator; ensure `pycaw` installed |
| Volume not changing (macOS) | Extend `_set_volume` with `subprocess('osascript', ...)` |
| Low FPS | Lower resolution: `--width 640 --height 480` |
| Hand not detected | Improve lighting; keep hand 30–80 cm from camera |
| PyAutoGUI import error | `pip install pyautogui` (Linux may need `python3-xlib`) |

---

## Future Extensions

### 1. Smart Home Control
Replace mouse/media outputs with MQTT / Home Assistant API calls.  
Map gestures to light on/off, thermostat up/down, etc.

```python
# Sketch
import paho.mqtt.client as mqtt
client.publish("home/lights", "ON")
```

### 2. Sign Language Recognition
Train a classifier (LSTM or Transformer) on hand-landmark sequences.  
Plug in after `HandTracker.process()`:

```python
sequence = collect_frames(30)          # 30-frame window
gesture  = sign_model.predict(sequence)
```

### 3. AR Interaction
Use OpenCV's `aruco` module or a depth camera (Intel RealSense) to anchor virtual objects in 3D space and interact with them via pinch/grab gestures.

### 4. Game Control
Map gesture outputs to `pynput` key presses for WASD movement, jump, fire, etc.  
Works with any game that accepts keyboard input.

```python
from pynput.keyboard import Key, Controller
keyboard = Controller()
keyboard.press(Key.space)  # jump
```

---

## Contributing

Pull requests welcome!  
Please open an issue first if you plan a large change.

---

## License

MIT License — free for personal and commercial use.
