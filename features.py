import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6,
                       min_tracking_confidence=0.6)

def extract(frame_rgb):
    """Returns (126-number vector, hand_found, raw_result)."""
    res = hands.process(frame_rgb)
    vec = {"Left": np.zeros(63), "Right": np.zeros(63)}
    if res.multi_hand_landmarks:
        for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
            pts -= pts[0]                           # wrist becomes the origin
            pts /= (np.abs(pts).max() + 1e-6)       # same size at any distance
            vec[hd.classification[0].label] = pts.flatten()
    found = res.multi_hand_landmarks is not None
    return np.concatenate([vec["Left"], vec["Right"]]), found, res