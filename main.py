import cv2
import mediapipe as mp
import numpy as np
import math

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

# --------------------------------------------------------
# Ensure alpha channel
# --------------------------------------------------------
def add_alpha_channel(img):
    if img is None:
        return None
    if img.shape[2] == 3:
        b, g, r = cv2.split(img)
        alpha = np.ones(b.shape, dtype=b.dtype) * 255
        img = cv2.merge([b, g, r, alpha])
    return img

# --------------------------------------------------------
# Load all monkey overlays
# --------------------------------------------------------
overlay_images = {
    "peace": add_alpha_channel(cv2.imread("peace.png", cv2.IMREAD_UNCHANGED)),
    "thinking": add_alpha_channel(cv2.imread("thinking.png", cv2.IMREAD_UNCHANGED)),
    "shh": add_alpha_channel(cv2.imread("monkey_shh.png", cv2.IMREAD_UNCHANGED)),
    "smile": add_alpha_channel(cv2.imread("monkey_smile.png", cv2.IMREAD_UNCHANGED)),
}

# --------------------------------------------------------
# Check image loading
# --------------------------------------------------------
for name, img in overlay_images.items():
    if img is None:
        print(f"[ERROR] Image '{name}' not found!")
    else:
        print(f"[INFO] Loaded '{name}' with shape {img.shape}")

# --------------------------------------------------------
# Overlay transparent image
# --------------------------------------------------------
def overlay_transparent(background, overlay, x, y, scale=1):
    if overlay is None:
        return background
    h, w = overlay.shape[:2]
    overlay = cv2.resize(overlay, (int(w * scale), int(h * scale)))
    h, w = overlay.shape[:2]

    if x >= background.shape[1] or y >= background.shape[0]:
        return background

    y1, y2 = max(0, y), min(background.shape[0], y + h)
    x1, x2 = max(0, x), min(background.shape[1], x + w)
    overlay_crop = overlay[0:y2 - y1, 0:x2 - x1]

    if overlay_crop.shape[2] == 4:
        alpha = overlay_crop[:, :, 3] / 255.0
        for c in range(3):
            background[y1:y2, x1:x2, c] = (
                alpha * overlay_crop[:, :, c] + (1 - alpha) * background[y1:y2, x1:x2, c]
            )
    return background

# --------------------------------------------------------
# Hand gesture detection logic
# --------------------------------------------------------
def detect_hand_gesture(hand_landmarks):
    finger_tips = [8, 12, 16, 20]
    fingers = [hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y for tip in finger_tips]

    # ✌️ Peace: Index + Middle up
    if fingers[0] and fingers[1] and not any(fingers[2:]):
        return "peace"

    # ☝️ Shh now (only index up)
    elif fingers[0] and not any(fingers[1:]):
        return "shh"  # swapped logic

    return None

# --------------------------------------------------------
# Thinking detection (finger near lips)
# --------------------------------------------------------
def is_finger_near_lips(face_landmarks, hand_landmarks, h, w):
    mouth_top = face_landmarks.landmark[13]
    mouth_bottom = face_landmarks.landmark[14]
    finger_tip = hand_landmarks.landmark[8]
    mouth_x = int(w * (mouth_top.x + mouth_bottom.x) / 2)
    mouth_y = int(h * (mouth_top.y + mouth_bottom.y) / 2)
    finger_x = int(w * finger_tip.x)
    finger_y = int(h * finger_tip.y)
    distance = math.hypot(finger_x - mouth_x, finger_y - mouth_y)
    return distance < 40  # adjust sensitivity

# --------------------------------------------------------
# Smile detection (mouth open ratio)
# --------------------------------------------------------
def is_smiling(face_landmarks):
    left_mouth = face_landmarks.landmark[61]
    right_mouth = face_landmarks.landmark[291]
    top_lip = face_landmarks.landmark[13]
    bottom_lip = face_landmarks.landmark[14]
    width = abs(right_mouth.x - left_mouth.x)
    height = abs(top_lip.y - bottom_lip.y)
    return (height / width) > 0.30

# --------------------------------------------------------
# Main loop (camera + logic)
# --------------------------------------------------------
cap = cv2.VideoCapture(0)
with mp_face.FaceMesh(refine_landmarks=True, min_detection_confidence=0.6) as face, \
     mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_result = face.process(rgb)
        hand_result = hands.process(rgb)
        h, w, _ = frame.shape

        overlay_key = None
        pos_x, pos_y = 100, 100

        # 😄 Smile detection
        if face_result.multi_face_landmarks:
            for face_landmarks in face_result.multi_face_landmarks:
                if is_smiling(face_landmarks):
                    overlay_key = "smile"
                    pos_x, pos_y = 50, 50
                    cv2.putText(frame, "Smile Detected 😄", (30, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                # 🤔 Thinking gesture (finger near mouth)
                if hand_result.multi_hand_landmarks:
                    for hand_landmarks in hand_result.multi_hand_landmarks:
                        if is_finger_near_lips(face_landmarks, hand_landmarks, h, w):
                            overlay_key = "thinking"  # swapped
                            pos_x, pos_y = int(w / 3), int(h / 4)
                            cv2.putText(frame, "Thinking 🤔", (30, 100),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

        # ✋ Hand gestures
        if hand_result.multi_hand_landmarks:
            for hand_landmarks in hand_result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                gesture = detect_hand_gesture(hand_landmarks)

                if gesture in ["peace", "shh"]:
                    overlay_key = gesture
                    wrist = hand_landmarks.landmark[0]
                    pos_x, pos_y = int(w * wrist.x) - 100, int(h * wrist.y) - 100
                    cv2.putText(frame, f"{gesture.title()} Gesture", (30, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # 🐵 Overlay the detected monkey
        if overlay_key and overlay_key in overlay_images:
            frame = overlay_transparent(frame, overlay_images[overlay_key], pos_x, pos_y, 0.6)

        cv2.imshow("Monkey Gesture Overlay (Swapped)", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC key
            break

cap.release()
cv2.destroyAllWindows()
