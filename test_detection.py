from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open CCTV video
video_path = "videos/test.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()

print("Video opened successfully!")
print("Starting YOLO detection...")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video finished.")
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    # Draw detection boxes
    annotated_frame = results[0].plot()

    # Display result
    cv2.imshow("BorderVision AI - YOLO Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Detection stopped.")