import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

BUTTON_RADIUS = 35
# menu layout: name -> (offset from menu center, BGR color)
MENU_CENTER_RADIUS = 20
MENU_BUTTONS = {
    "draw":  ((-92, -92), (255, 150, 0)),
    "undo":  ((0, -130), (200, 150, 255)),
    "erase": ((92, -92), (0, 0, 255)),
    "size":  ((130, 0), (0, 165, 255)),
    "color": ((92, 92), (0, 255, 0)),
    "clear": ((0, 130), (180, 180, 180)),
    "save":  ((-92, 92), (255, 100, 50)),
    "BG":    ((-130, 0), (220, 120, 120)),
}

BACKGROUND_MODES = ("Webcam", "Whiteboard", "Blackboard")
COLOR_SWATCH_RADIUS = 18
COLOR_SWATCH_HIT_RADIUS = 21
ERASE_CURSOR_COLOR = (150, 150, 150)

# the peace sign must be held this many frames to toggle the menu, and must be
# gone this many frames before it can toggle again (stops flicker double-toggles)
PEACE_HOLD_FRAMES = 5
PEACE_RELEASE_FRAMES = 8

PINCH_START_THRESHOLD = 0.35
PINCH_RELEASE_THRESHOLD = 0.45

# thumb tip distance from the palm center, as a fraction of hand size;
# below this the thumb counts as folded (raise if it misses, lower if it fires with thumb out)
THUMB_FOLDED_MAX = 0.65

MIN_BRUSH_SIZE = 1
MAX_BRUSH_SIZE = 30
DEFAULT_BRUSH_SIZE = 5
ERASER_MULTIPLIER = 5
UNDO_HISTORY_LIMIT = 20
PREVIOUS_POINT_WEIGHT = 0.7
CURRENT_POINT_WEIGHT = 0.3
NOTIFICATION_DURATION = 2.5


# ----------------------------------------------------------------------
# Geometry and gesture helpers
# ----------------------------------------------------------------------

def cursor_inside_button(cursor, button_pos, button_radius):
    x, y = cursor
    bx, by = button_pos

    dx = x - bx
    dy = y - by

    distance = (dx**2 + dy**2) ** 0.5

    return distance < button_radius


def get_connector_points(center, button_pos, center_radius, button_radius, gap=8):
    cx, cy = center
    bx, by = button_pos

    dx = bx - cx
    dy = by - cy

    distance = (dx**2 + dy**2) ** 0.5

    # start slightly outside the center circle
    start_distance = center_radius + gap

    start_x = int(cx + (dx / distance) * start_distance)
    start_y = int(cy + (dy / distance) * start_distance)

    # stop at the edge of the button circle
    end_x = int(bx - (dx / distance) * button_radius)
    end_y = int(by - (dy / distance) * button_radius)

    return (start_x, start_y), (end_x, end_y)


def clamp_menu_center(center, frame, margin_x, margin_y):
    x, y = center

    height, width, _ = frame.shape

    x = max(margin_x, min(width - margin_x, x))
    y = max(margin_y, min(height - margin_y, y))

    return (x, y)


def landmark_distance(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


# ----------------------------------------------------------------------
# Canvas rendering, export and undo
# ----------------------------------------------------------------------

def render_canvas(frame, canvas, background_mode):
    if background_mode == "Whiteboard":
        display = np.full_like(frame, 255)
    elif background_mode == "Blackboard":
        display = np.full_like(frame, 30)
    else:
        display = frame.copy()
    mask = canvas.any(axis=2)
    display[mask] = canvas[mask]
    return display


def save_drawing(canvas):
    if not canvas.any():
        return "Canvas is empty"
    try:
        folder = Path(__file__).resolve().parent / "drawings"
        folder.mkdir(exist_ok=True)
        filename = datetime.now().strftime("drawing_%Y%m%d_%H%M%S_%f.png")
        path = folder / filename
        image = cv2.cvtColor(canvas, cv2.COLOR_BGR2BGRA)
        # Empty pixels become transparent; stroke pixels remain opaque.
        image[:, :, 3] = canvas.any(axis=2).astype(np.uint8) * 255
        if not cv2.imwrite(str(path), image):
            return "Could not save drawing"
        print(f"Drawing saved: {path}")
        return "Drawing saved!"
    except (OSError, cv2.error) as error:
        print(f"Save failed: {error}")
        return "Could not save drawing"


def save_history(canvas, canvas_history, limit=UNDO_HISTORY_LIMIT):
    canvas_history.append(canvas.copy())

    if len(canvas_history) > limit:
        canvas_history.pop(0)


def finish_stroke(canvas, stroke_start_canvas, canvas_history):
    # Only keep the original canvas if the stroke actually changed it.
    if stroke_start_canvas is not None:
        if not np.array_equal(canvas, stroke_start_canvas):
            save_history(stroke_start_canvas, canvas_history)

    return None


def next_background(background_mode):
    """Cycle through the available display backgrounds."""
    return BACKGROUND_MODES[(BACKGROUND_MODES.index(background_mode) + 1) % len(BACKGROUND_MODES)]


# ----------------------------------------------------------------------
# User interface
# ----------------------------------------------------------------------

def draw_rounded_rect(img, p1, p2, radius, color, thickness=-1):
    x1, y1 = p1
    x2, y2 = p2
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    aa = cv2.LINE_AA

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for ccx, ccy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (ccx, ccy), r, color, -1, aa)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, aa)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, aa)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, aa)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, aa)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, thickness, aa)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, thickness, aa)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, aa)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 0, 90, 180, color, thickness, aa)


def draw_panel(frame, left, top, right, bottom, radius=18, alpha=0.7):
    # semi-transparent rounded panel so the camera feed shows through
    overlay = frame.copy()
    draw_rounded_rect(overlay, (left, top), (right, bottom), radius, (35, 35, 35), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    draw_rounded_rect(frame, (left, top), (right, bottom), radius, (190, 190, 190), 1)


def draw_menu(frame, center, cursor, background_mode):
    cx, cy = center
    font = cv2.FONT_HERSHEY_SIMPLEX

    # black dot in the middle
    cv2.circle(frame, center, MENU_CENTER_RADIUS, (0, 0, 0), -1)

    positions = {}
    for name, (offset, color) in MENU_BUTTONS.items():
        pos = (cx + offset[0], cy + offset[1])
        positions[name] = pos

        # connector line from center to button edge
        start, end = get_connector_points(center, pos, MENU_CENTER_RADIUS, BUTTON_RADIUS)
        cv2.line(frame, start, end, color, 3)

        # filled when hovered, outline otherwise
        hovering = cursor_inside_button(cursor, pos, BUTTON_RADIUS)
        cv2.circle(frame, pos, BUTTON_RADIUS, color, -1 if hovering else 3)

        # label centered on the button
        (text_w, text_h), _ = cv2.getTextSize(name, font, 0.5, 2)
        cv2.putText(frame, name, (pos[0] - text_w // 2, pos[1] + text_h // 2),
                    font, 0.5, (30, 30, 30) if background_mode == "Whiteboard" or hovering else (255, 255, 255), 2)

    return positions


def draw_size_menu(frame, center, brush_size, dragging_slider, draw_color=(255, 255, 255)):
    cx, cy = center
    aa = cv2.LINE_AA
    font = cv2.FONT_HERSHEY_SIMPLEX
    orange = (0, 165, 255)
    track_gray = (95, 95, 95)

    panel_width = 110
    panel_height = 240

    left = cx - panel_width // 2
    top = cy - panel_height // 2
    right = cx + panel_width // 2
    bottom = cy + panel_height // 2

    draw_panel(frame, left, top, right, bottom)

    slider_x = cx
    slider_top = top + 28
    slider_bottom = bottom - 82

    knob_y = int(np.interp(brush_size, [MIN_BRUSH_SIZE, MAX_BRUSH_SIZE], [slider_bottom, slider_top]))

    # track, with the part below the knob filled in
    cv2.line(frame, (slider_x, slider_top), (slider_x, slider_bottom), track_gray, 8, aa)
    cv2.circle(frame, (slider_x, slider_top), 4, track_gray, -1, aa)
    cv2.circle(frame, (slider_x, slider_bottom), 4, track_gray, -1, aa)
    cv2.line(frame, (slider_x, slider_bottom), (slider_x, knob_y), orange, 8, aa)
    cv2.circle(frame, (slider_x, slider_bottom), 4, orange, -1, aa)

    # knob grows a little while it's being dragged
    knob_radius = 14 if dragging_slider else 11
    cv2.circle(frame, (slider_x, knob_y), knob_radius, orange, -1, aa)
    cv2.circle(frame, (slider_x, knob_y), knob_radius, (255, 255, 255), 2, aa)

    # live brush preview (faint ring shows the max size)
    preview_y = bottom - 50
    preview_radius = max(2, brush_size // 2)
    cv2.circle(frame, (cx, preview_y), MAX_BRUSH_SIZE // 2, track_gray, 1, aa)
    cv2.circle(frame, (cx, preview_y), preview_radius, draw_color, -1, aa)
    cv2.circle(frame, (cx, preview_y), preview_radius, (255, 255, 255), 1, aa)

    label = str(brush_size)
    (text_w, _), _ = cv2.getTextSize(label, font, 0.55, 2)
    cv2.putText(frame, label, (cx - text_w // 2, bottom - 14), font, 0.55, (255, 255, 255), 2, aa)

    return slider_x, slider_top, slider_bottom, knob_y


def draw_color_menu(frame, center, cursor, draw_color):
    cx, cy = center
    aa = cv2.LINE_AA

    panel_width = 196
    panel_height = 156

    left = cx - panel_width // 2
    top = cy - panel_height // 2
    right = cx + panel_width // 2
    bottom = cy + panel_height // 2

    draw_panel(frame, left, top, right, bottom)

    colors = {
        "red": (0, 0, 255),
        "orange": (0, 165, 255),
        "yellow": (0, 255, 255),
        "green": (80, 200, 60),

        "teal": (180, 200, 40),
        "blue": (255, 120, 70),
        "purple": (200, 90, 170),
        "pink": (180, 105, 255),

        "brown": (45, 82, 160),
        "gray": (160, 160, 160),
        "white": (255, 255, 255),
        "black": (20, 20, 20),  # near-black: pure (0, 0, 0) would count as "empty" on the canvas
    }

    cols = 4
    spacing = 44

    buttons = {}

    for i, (name, color) in enumerate(colors.items()):
        row = i // cols
        col = i % cols

        x = int(cx + (col - (cols - 1) / 2) * spacing)
        y = int(cy + (row - 1) * spacing)

        hovering = cursor_inside_button(cursor, (x, y), COLOR_SWATCH_HIT_RADIUS)
        selected = color == draw_color

        # hovered swatch grows slightly
        radius = COLOR_SWATCH_RADIUS + (3 if hovering else 0)

        cv2.circle(frame, (x, y), radius, color, -1, aa)
        # thin edge so dark colors still read against the panel
        cv2.circle(frame, (x, y), radius, (120, 120, 120), 1, aa)

        # selected swatch gets a white ring around it
        if selected:
            cv2.circle(frame, (x, y), COLOR_SWATCH_RADIUS + 6, (255, 255, 255), 2, aa)

        buttons[name] = (x, y)

    return buttons, colors


def draw_help(frame, background_mode):
    height = frame.shape[0]

    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (30, 30, 30) if background_mode == "Whiteboard" else (255, 255, 255)

    cv2.putText(frame, "Peace Sign: Open/Close Menu",
                (20, height - 70), font, 0.5, color, 1)

    cv2.putText(frame, "Pinch: Draw / Erase / Select",
                (20, height - 45), font, 0.5, color, 1)

    cv2.putText(frame, "S: Save | B: Background | Q: Quit",
                (20, height - 20), font, 0.5, color, 1)


def draw_status(frame, active_tool, brush_size, draw_color, background_mode):
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_color = (30, 30, 30) if background_mode == "Whiteboard" else (255, 255, 255)

    mode_text = "None"
    if active_tool == "draw":
        mode_text = "Draw"
    elif active_tool == "erase":
        mode_text = "Erase"

    cv2.putText(frame, f"Tool: {mode_text}", (20, 30), font, 0.6, text_color, 2)

    cv2.putText(frame, f"Size: {brush_size}", (20, 60), font, 0.6, text_color, 2)

    cv2.circle(frame, (30, 90), 12, draw_color, -1)

    cv2.circle(frame, (30, 90), 12, text_color, 2)

    cv2.putText(frame, "Color", (50, 97), font, 0.6, text_color, 2)


def draw_cursor(img, pos, active_tool, brush_size, draw_color, menu_active, background_mode):
    # normal cursor: any menu is open, or no tool is selected yet
    if menu_active or active_tool not in ("draw", "erase"):
        cursor_color = (30, 30, 30) if background_mode == "Whiteboard" else (255, 255, 255)
        cv2.circle(img, pos, 12, cursor_color, 2)
        cv2.circle(img, pos, 3, cursor_color, -1)
        return

    if active_tool == "draw":
        # brush preview: filled circle in the selected color (line thickness = diameter)
        radius = max(2, brush_size // 2)
        cv2.circle(img, pos, radius, draw_color, -1, cv2.LINE_AA)
        cv2.circle(img, pos, radius, (30, 30, 30) if background_mode == "Whiteboard" else (255, 255, 255), 1, cv2.LINE_AA)

    else:
        # eraser preview: gray circle, same size the eraser really clears (brush_size * ERASER_MULTIPLIER wide)
        radius = max(2, (brush_size * ERASER_MULTIPLIER) // 2)
        overlay = img.copy()
        cv2.circle(overlay, pos, radius, ERASE_CURSOR_COLOR, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
        cv2.circle(img, pos, radius, ERASE_CURSOR_COLOR, 2, cv2.LINE_AA)


def draw_notification(frame, message):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(message, font, 0.6, 2)
    x = max(5, (frame.shape[1] - w) // 2)
    cv2.rectangle(frame, (x - 5, 8), (x + w + 5, 20 + h), (35, 35, 35), -1)
    cv2.putText(frame, message, (x, 15 + h), font, 0.6, (255, 255, 255), 2)


# ----------------------------------------------------------------------
# Camera and MediaPipe initialization
# ----------------------------------------------------------------------

# Open the webcam and stop if it is unavailable.
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    sys.exit(1)

start_time = time.time()

# Configure MediaPipe to track one hand in video mode.
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

model_path = Path(__file__).resolve().parent / "hand_landmarker.task"

if not model_path.is_file():
    print(f"Error: Hand landmarker model not found at {model_path}")
    sys.exit(1)

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

# Read an initial frame to determine the canvas dimensions.
ret, frame = cap.read()

# Stop if the initial frame cannot be captured.
if not ret:
    print("Cannot capture frame")
    sys.exit(1)

canvas = np.zeros_like(frame)


# ----------------------------------------------------------------------
# Application state
# ----------------------------------------------------------------------

# Drawing state
previous_x = None
previous_y = None
brush_size = DEFAULT_BRUSH_SIZE
draw_color = (0, 0, 255)
active_tool = None
canvas_history = []
stroke_start_canvas = None

# Menu state
menu_open = False
menu_center = None
size_menu_open = False
size_menu_center = None
color_menu_open = False
color_menu_center = None
dragging_slider = False

# Gesture state
peace_hold_frames = 0
peace_release_frames = 0
peace_latched = False
wait_for_release = False
pinch_active = False

# Display state
background_mode = "Webcam"
notification = ""
notification_end_time = 0


# ----------------------------------------------------------------------
# Main application loop
# ----------------------------------------------------------------------

# Process one camera frame per iteration.
while cap.isOpened():
    ret, frame = cap.read()

    # Stop safely if the camera stops returning frames.
    if not ret:
        print("Lost camera frame, exiting")
        break

    # Mirror the camera so the cursor follows natural hand movement.
    frame = cv2.flip(frame, 1)

    # Composite the canvas first so menus appear above the strokes.
    display_frame = render_canvas(frame, canvas, background_mode)

    # MediaPipe expects RGB; OpenCV captures BGR.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Wrap the RGB frame for MediaPipe.
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Video mode requires a timestamp in milliseconds.
    timestamp_ms = int((time.time() - start_time) * 1000)

    # Detect hand landmarks in the original camera image, regardless of background.
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    # Reset the cursor each frame; draw it only if a hand is detected.
    cursor_pos = None

    # Read the 21 landmarks of the detected hand.
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        thumb_tip = hand[4]

        index_tip = hand[8]
        index_pip = hand[6]

        middle_tip = hand[12]
        middle_pip = hand[10]

        ring_tip = hand[16]
        ring_pip = hand[14]

        pinky_tip = hand[20]
        pinky_pip = hand[18]

        wrist = hand[0]

        hand_size = landmark_distance(wrist, hand[9])  # wrist to middle knuckle

        # a finger is "up" if its tip is farther from the wrist than its middle joint
        # (works even when the hand is tilted, unlike comparing y values)
        index_up = landmark_distance(wrist, index_tip) > landmark_distance(wrist, index_pip)
        middle_up = landmark_distance(wrist, middle_tip) > landmark_distance(wrist, middle_pip)
        ring_up = landmark_distance(wrist, ring_tip) > landmark_distance(wrist, ring_pip)
        pinky_up = landmark_distance(wrist, pinky_tip) > landmark_distance(wrist, pinky_pip)

        # thumb is folded when its tip sits close to the center of the palm
        # (average of the wrist and the four finger knuckles), whatever the other fingers do
        palm_x = sum(hand[i].x for i in (0, 5, 9, 13, 17)) / 5
        palm_y = sum(hand[i].y for i in (0, 5, 9, 13, 17)) / 5
        thumb_palm_dist = (((thumb_tip.x - palm_x) ** 2 + (thumb_tip.y - palm_y) ** 2) ** 0.5) / hand_size
        thumb_folded = thumb_palm_dist < THUMB_FOLDED_MAX

        # calculate pinch distance relative to hand size
        distance = landmark_distance(index_tip, thumb_tip)
        pinch_ratio = distance / max(hand_size, 0.000001)

        # Separate start and release thresholds prevent flickering near the pinch boundary.
        if pinch_active:
            pinching = pinch_ratio < PINCH_RELEASE_THRESHOLD
        else:
            pinching = pinch_ratio < PINCH_START_THRESHOLD

        # midpoint between index tip and thumb tip for cursor
        cursor_x = (index_tip.x + thumb_tip.x) / 2
        cursor_y = (index_tip.y + thumb_tip.y) / 2

        # convert mediapipe landmark coordinates to opencv pixel coordinates
        height, width, _ = frame.shape
        x = int(cursor_x * width)
        y = int(cursor_y * height)

        cursor_pos = (x, y)

        # A peace sign requires two extended fingers and a folded thumb.
        peace_sign = (index_up and middle_up and not ring_up and not pinky_up and thumb_folded)

        # menu toggle: hold the peace sign briefly, release it fully to toggle again
        if peace_sign:
            peace_release_frames = 0
            if not peace_latched:
                peace_hold_frames += 1
        else:
            peace_hold_frames = max(0, peace_hold_frames - 1)
            peace_release_frames += 1
            if peace_release_frames >= PEACE_RELEASE_FRAMES:
                peace_latched = False

        if peace_hold_frames >= PEACE_HOLD_FRAMES and not peace_latched:
            peace_latched = True
            peace_hold_frames = 0

            if size_menu_open and not dragging_slider:
                size_menu_open = False
                size_menu_center = None

            elif color_menu_open:
                color_menu_open = False
                color_menu_center = None

            else:
                menu_open = not menu_open
                if menu_open:
                    menu_center = clamp_menu_center((x, y), frame, 168, 168)

        # Render the radial menu and retrieve button positions.
        buttons = {}
        if menu_open and menu_center is not None:
            buttons = draw_menu(display_frame, menu_center, (x, y), background_mode)

        # A click occurs only on the first frame of a pinch.
        pinch_clicked = False
        if pinching and not pinch_active:
            pinch_clicked = True
            pinch_active = True
        elif not pinching:
            pinch_active = False

        # Render the brush-size slider and handle dragging.
        if size_menu_open and size_menu_center is not None:
            slider_x, slider_top, slider_bottom, knob_y = draw_size_menu(display_frame, size_menu_center, brush_size, dragging_slider, draw_color)

            dx = x - slider_x
            dy = y - knob_y
            knob_distance = (dx**2 + dy**2) ** 0.5

            if pinch_clicked and knob_distance < 26:
                dragging_slider = True

            if dragging_slider and pinching:
                raw_size = np.interp(y, [slider_top, slider_bottom], [MAX_BRUSH_SIZE, MIN_BRUSH_SIZE])

                brush_size = round(raw_size / 2) * 2
                brush_size = max(MIN_BRUSH_SIZE, min(MAX_BRUSH_SIZE, brush_size))

            if dragging_slider and not pinching:
                dragging_slider = False
                size_menu_open = False

        # Render the color palette and handle swatch selection.
        if color_menu_open and color_menu_center is not None:
            color_buttons, colors = draw_color_menu(display_frame, color_menu_center, (x, y), draw_color)

        if color_menu_open and pinch_clicked:
            for name, pos in color_buttons.items():
                if cursor_inside_button((x, y), pos, COLOR_SWATCH_HIT_RADIUS):
                    draw_color = colors[name]
                    color_menu_open = False
                    color_menu_center = None
                    wait_for_release = True
                    break

        # Finish any pending stroke before a menu action can change the canvas.
        if menu_open or size_menu_open or color_menu_open:
            stroke_start_canvas = finish_stroke(canvas, stroke_start_canvas, canvas_history)
            previous_x = None
            previous_y = None

        # Handle radial menu selections on a new pinch.
        if menu_open and pinch_clicked:
            if cursor_inside_button((x, y), buttons["draw"], BUTTON_RADIUS):
                active_tool = "draw"
                menu_open = False
                wait_for_release = True

            elif cursor_inside_button((x, y), buttons["undo"], BUTTON_RADIUS):
                if canvas_history:
                    canvas = canvas_history.pop()
                menu_open = False
                wait_for_release = True

            elif cursor_inside_button((x, y), buttons["erase"], BUTTON_RADIUS):
                active_tool = "erase"
                menu_open = False
                wait_for_release = True

            elif cursor_inside_button((x, y), buttons["size"], BUTTON_RADIUS):
                menu_open = False
                size_menu_open = True
                size_menu_center = clamp_menu_center((x, y), frame, 65, 120)
                wait_for_release = True

            elif cursor_inside_button((x, y), buttons["color"], BUTTON_RADIUS):
                menu_open = False
                color_menu_open = True
                color_menu_center = clamp_menu_center((x, y), frame, 100, 80)
                wait_for_release = True

            elif cursor_inside_button((x, y), buttons["save"], BUTTON_RADIUS):
                notification = save_drawing(canvas)
                notification_end_time = time.monotonic() + NOTIFICATION_DURATION
                menu_open = False
                wait_for_release = True

            elif cursor_inside_button((x, y), buttons["BG"], BUTTON_RADIUS):
                background_mode = next_background(background_mode)
                notification = background_mode + " mode"
                notification_end_time = time.monotonic() + NOTIFICATION_DURATION
                menu_open = False
                wait_for_release = True

            elif cursor_inside_button((x, y), buttons["clear"], BUTTON_RADIUS):
                if canvas.any():
                    save_history(canvas, canvas_history)
                    canvas[:] = 0
                menu_open = False
                wait_for_release = True

        if not pinching:
            wait_for_release = False

        # Draw or erase only when no menu is active and the previous click is released.
        if pinching and not menu_open and not size_menu_open and not color_menu_open and not wait_for_release:
            if previous_x is not None and previous_y is not None:
                # Blend the previous and current positions to reduce jitter.
                smooth_x = int(previous_x * PREVIOUS_POINT_WEIGHT + x * CURRENT_POINT_WEIGHT)
                smooth_y = int(previous_y * PREVIOUS_POINT_WEIGHT + y * CURRENT_POINT_WEIGHT)

                if active_tool == "draw":
                    cv2.line(canvas, (previous_x, previous_y), (smooth_x, smooth_y), draw_color, brush_size)

                elif active_tool == "erase":
                    cv2.line(canvas, (previous_x, previous_y), (smooth_x, smooth_y), (0, 0, 0), brush_size * ERASER_MULTIPLIER)

                previous_x = smooth_x
                previous_y = smooth_y

            else:
                # Keep a temporary snapshot until the stroke actually changes the canvas.
                if active_tool in ("draw", "erase"):
                    stroke_start_canvas = canvas.copy()
                    previous_x = x
                    previous_y = y

        else:
            stroke_start_canvas = finish_stroke(canvas, stroke_start_canvas, canvas_history)
            previous_x = None
            previous_y = None

    # no hand detected
    else:
        # Finish the stroke if hand tracking is lost.
        stroke_start_canvas = finish_stroke(canvas, stroke_start_canvas, canvas_history)

        # reset drawing position
        previous_x = None
        previous_y = None

        # Stop dragging the size slider.
        dragging_slider = False

        # reset gesture states
        pinch_active = False
        peace_hold_frames = 0
        peace_release_frames = 0
        peace_latched = False

        # prevent drawing until a fresh pinch
        wait_for_release = True

    # Rebuild the display after canvas changes unless a menu has already been drawn.
    # This keeps menus above strokes and shows drawing, undo and clear immediately.
    if not (menu_open or size_menu_open or color_menu_open):
        display_frame = render_canvas(frame, canvas, background_mode)

    # cursor goes on top of the strokes; normal cursor whenever a menu is open
    if cursor_pos is not None:
        any_menu_open = menu_open or size_menu_open or color_menu_open
        draw_cursor(display_frame, cursor_pos, active_tool, brush_size, draw_color, any_menu_open, background_mode)

    draw_help(display_frame, background_mode)
    draw_status(display_frame, active_tool, brush_size, draw_color, background_mode)

    if time.monotonic() < notification_end_time:
        draw_notification(display_frame, notification)

    cv2.imshow("Webcam Feed", display_frame)

    # Handle keyboard shortcuts.
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        notification = save_drawing(canvas)
        notification_end_time = time.monotonic() + NOTIFICATION_DURATION
    elif key == ord("b"):
        background_mode = next_background(background_mode)
        notification = background_mode + " mode"
        notification_end_time = time.monotonic() + NOTIFICATION_DURATION


# ----------------------------------------------------------------------
# Release resources
# ----------------------------------------------------------------------

cap.release()
cv2.destroyAllWindows()
landmarker.close()
