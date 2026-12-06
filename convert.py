import cv2, os, csv, random
import mediapipe as mp
import numpy as np

ROOT = "data/isl_dataset"
OUT = "data/data.csv"
MAX_PER_SIGN = 100        # rows kept per sign
FRAMES_PER_VIDEO = 15     # evenly spaced frames taken from each video
KEEP = ["food", "water", "help", "yes", "no", "hello"]

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
IMAGE_EXT = (".jpg", ".jpeg", ".png")

hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                 min_detection_confidence=0.5)

def to_vector(frame_bgr):
    res = hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        return None
    vec = {"Left": np.zeros(63), "Right": np.zeros(63)}
    for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
        pts = np.array([[q.x, q.y, q.z] for q in lm.landmark])
        pts -= pts[0]
        pts /= (np.abs(pts).max() + 1e-6)
        vec[hd.classification[0].label] = pts.flatten()
    return np.concatenate([vec["Left"], vec["Right"]])

# group files by parent folder name (= sign label)
groups = {}
for path, _, files in os.walk(ROOT):
    for f in files:
        if f.lower().endswith(VIDEO_EXT + IMAGE_EXT):
            groups.setdefault(os.path.basename(path), []).append(os.path.join(path, f))

print("Found signs:", {k: len(v) for k, v in groups.items()})
if not groups:
    print("No images or videos found under", ROOT)

total = 0
with open(OUT, "w", newline="") as out:
    w = csv.writer(out)
    for label, paths in sorted(groups.items()):
        if KEEP and label not in KEEP:
            continue
        random.Random(0).shuffle(paths)   # mix videos so rows come from many signers
        done = 0
        for p in paths:
            if done >= MAX_PER_SIGN:
                break
            if p.lower().endswith(IMAGE_EXT):
                frames = [cv2.imread(p)]
            else:
                cap = cv2.VideoCapture(p)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                idxs = np.linspace(0, max(n - 1, 0), FRAMES_PER_VIDEO).astype(int)
                frames = []
                for i in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                    ok, fr = cap.read()
                    if ok:
                        frames.append(fr)
                cap.release()
            for fr in frames:
                if fr is None or done >= MAX_PER_SIGN:
                    continue
                v = to_vector(fr)
                if v is not None:
                    w.writerow([label, *v])
                    done += 1
        total += done
        print(f"{label}: {done} rows")
print("Wrote", total, "rows to", OUT)