# Air-Drawing Virtual Whiteboard

Project Description

The Air-Drawing Virtual Whiteboard is an HCI project that allows users to draw and interact with a virtual whiteboard using hand gestures. The application uses a standard webcam to track hand movements without requiring a mouse or touchscreen.

The application was developed using Python, OpenCV, MediaPipe, and NumPy.

## Features
- Real-time hand and finger tracking
- Gesture-based drawing and erasing
- Gesture-controlled radial menu
- Adjustable brush size
- 12 drawing colors
- Undo and clear functionality
- Dynamic cursor previews
- Drawing smoothing
- PNG drawing export
- Webcam, whiteboard, and blackboard backgrounds

## Implementation Progress
### Milestone 1
- Implemented webcam input using OpenCV.
- Implemented hand landmark detection using MediaPipe.
- Created the basic drawing and erasing functionality.
- Implemented pinch gestures and the initial radial menu.
- Established the core functionality of the application.

### Milestone 2
- Added smoothing to reduce jitter while drawing.
- Improved state management when hand tracking is lost.
- Reset drawing coordinates and gesture variables when no hand is detected.
- Improved undo history by only saving snapshots when a drawing tool is active.
- Improved the model file path handling.

### Milestone 3
- Refactored the radial menu to use a data-driven approach.
- Added a canvas mask to prevent drawing colors from appearing washed out.
- Improved peace-sign gesture detection.
- Changed finger detection to use landmark distances instead of vertical coordinate comparisons.
- Improved menu opening and closing behavior to reduce accidental activations.

### Milestone 4
- Redesigned the menus and brush size slider.
- Added a live brush size preview.
- Expanded and improved the color selection menu.
- Added tool-specific cursor appearances for drawing, erasing, and menu navigation.
- Improved pinch detection using hand-size-relative distances and separate activation and release thresholds.
- Improved undo history to prevent unnecessary snapshots.
- Added the ability to save drawings as PNG files.
- Added webcam, whiteboard, and blackboard background modes.
- Added notifications for saving drawings and switching backgrounds.

## Installation
Install the required Python libraries:
```bash
pip install opencv-python mediapipe numpy
```
Make sure the `hand_landmarker.task` model file is located in the same directory as `main.py`.

Run the application:
```bash
python main.py
```
A working webcam is required.


## Controls
| Input | Action |
| :--- | :--- |
| Move hand | Move cursor |
| Peace-sign gesture | Open or close menu |
| Pinch thumb and index finger | Draw, erase, or select |
| Pinch and drag | Adjust brush size |
| `S` | Save drawing |
| `B` | Change background |
| `Q` | Quit application |

