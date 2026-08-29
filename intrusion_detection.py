from ultralytics import YOLO
import cv2
import os
from datetime import datetime

from database import initialize_database, add_incident

# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = "yolo11n.pt"
VIDEO_PATH = "videos/test.mp4"

# Restricted zone
ZONE_X1 = 1250
ZONE_Y1 = 500
ZONE_X2 = 1750
ZONE_Y2 = 900

# Number of frames the zone must stay empty
# before the system is ready for a new alert.
REARM_FRAMES = 30

# ==========================================
# CREATE ALERT FOLDER
# ==========================================

os.makedirs("alerts", exist_ok=True)

# ==========================================
# INITIALIZE DATABASE
# ==========================================

initialize_database()
# ==========================================
# LOAD MODEL
# ==========================================

model = YOLO(MODEL_PATH)

# ==========================================
# OPEN VIDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()

print("======================================")
print("       BORDERVISION AI")
print("       INTRUSION DETECTION")
print("======================================")
print("Video opened successfully!")
print("Press Q to quit.")

# ==========================================
# ALERT STATE
# ==========================================

# Is there currently someone inside the zone?
zone_occupied = False

# Number of consecutive frames with nobody
# inside the zone.
empty_frames = 0

# Total number of intrusion events
intrusion_count = 0

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video finished.")
        break

    # --------------------------------------
    # YOLO TRACKING
    # --------------------------------------

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    # --------------------------------------
    # DRAW RESTRICTED ZONE
    # --------------------------------------

    cv2.rectangle(
        frame,
        (ZONE_X1, ZONE_Y1),
        (ZONE_X2, ZONE_Y2),
        (0, 0, 255),
        3
    )

    cv2.putText(
        frame,
        "RESTRICTED ZONE",
        (ZONE_X1, ZONE_Y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # --------------------------------------
    # CHECK DETECTIONS
    # --------------------------------------

    person_inside = False
    person_data = None

    boxes = results[0].boxes

    if boxes is not None and boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        for track_id, class_id, confidence, box in zip(
            track_ids,
            classes,
            confidences,
            coordinates
        ):

            # Only people
            if class_id != 0:
                continue

            x1, y1, x2, y2 = map(int, box)

            # Center of person
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # ----------------------------------
            # CHECK IF PERSON IS IN ZONE
            # ----------------------------------

            inside_zone = (
                ZONE_X1 <= center_x <= ZONE_X2
                and
                ZONE_Y1 <= center_y <= ZONE_Y2
            )

            if inside_zone:

                person_inside = True

                person_data = {
                    "track_id": track_id,
                    "confidence": confidence,
                    "box": (x1, y1, x2, y2)
                }

                # Draw warning
                cv2.putText(
                    frame,
                    "INTRUSION!",
                    (x1, y1 - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    3
                )

                # Draw center
                cv2.circle(
                    frame,
                    (center_x, center_y),
                    6,
                    (255, 255, 255),
                    -1
                )

    # ======================================
    # EVENT-BASED ALERT LOGIC
    # ======================================

    if person_inside:

        # Zone is occupied
        empty_frames = 0

        # ----------------------------------
        # NEW INTRUSION EVENT
        # ----------------------------------

        if not zone_occupied:

            zone_occupied = True
            intrusion_count += 1

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            filename = (
                f"alerts/"
                f"intrusion_{intrusion_count}_"
                f"{timestamp}.jpg"
            )

            # Save evidence
            cv2.imwrite(filename, frame)

            # Save incident to database
            add_incident(
            event_type="INTRUSION",
            camera_id="CAM-01",
            object_type="PERSON",
            confidence=confidence,
            evidence_path=filename
                )

            track_id = person_data["track_id"]
            confidence = person_data["confidence"]

            print()
            print("======================================")
            print("🚨 NEW INTRUSION DETECTED")
            print("======================================")
            print(f"Event ID   : {intrusion_count}")
            print(f"Tracker ID : {track_id}")
            print(f"Confidence : {confidence:.2f}")
            print(f"Evidence   : {filename}")
            print("======================================")

    else:

        # ----------------------------------
        # NO PERSON IN ZONE
        # ----------------------------------

        empty_frames += 1

        # Wait until zone has been empty
        # for enough frames.
        if empty_frames >= REARM_FRAMES:

            if zone_occupied:

                print("Zone is clear.")
                print("System re-armed.")

            zone_occupied = False

    # ======================================
    # STATUS DISPLAY
    # ======================================

    if zone_occupied:

        status = "⚠ ZONE OCCUPIED"

    else:

        status = "✓ ZONE CLEAR"

    cv2.putText(
        frame,
        status,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0) if not zone_occupied else (0, 0, 255),
        3
    )

    # Event counter
    cv2.putText(
        frame,
        f"Intrusions: {intrusion_count}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # ======================================
    # DISPLAY
    # ======================================

    cv2.imshow(
        "BorderVision AI - Intrusion Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()

print()
print("======================================")
print("Intrusion detection stopped.")
print(f"Total intrusion events: {intrusion_count}")
print("======================================")