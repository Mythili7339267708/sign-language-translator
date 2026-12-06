import cv2
import csv
import os
import sys
from features import extract, mp_hands, mp_draw

if len(sys.argv) < 2:
    print("Usage: python collect.py <label>   e.g. python collect.py food")
    sys.exit()

label = sys.argv[1]
os.makedirs("data", exist_ok=True)
csv_path = os.path.join("data", "data.csv")

cap = cv2.VideoCapture(0)
recording = False
count = 0

with open(csv_path, "a", newline="") as f:      # "a" = append, keeps dataset rows
    writer = csv.writer(f)
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # MediaPipe runs on the UNFLIPPED frame so it matches the dataset videos
        x, found, res = extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if found:
            for hand in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            if recording:
                writer.writerow([label, *x])
                count += 1

        view = cv2.flip(frame, 1)               # mirror only for display
        status = "RECORDING" if recording else "PAUSED (press s)"
        color = (0, 0, 255) if recording else (0, 255, 255)
        cv2.putText(view, f"{label}: {count}  {status}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow("Collect data (s = start/stop, q = quit)", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            recording = not recording
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()