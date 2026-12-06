
import cv2

# Open the laptop webcam
cap = cv2.VideoCapture(0)

# Check whether the camera opened
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("Webcam started successfully!")
print("Press Q to close the camera")

while True:

    # Capture one frame
    ret, frame = cap.read()

    if not ret:
        print("Cannot receive video")
        break

    # Flip the video horizontally
    frame = cv2.flip(frame, 1)

    # Display the video
    cv2.imshow("My First Webcam Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam
cap.release()

# Close all windows
cv2.destroyAllWindows()
