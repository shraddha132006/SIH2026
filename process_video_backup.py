from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import math
from database import initialize_database, add_incident


from database import (
    initialize_database,
    create_intrusion,
    close_intrusion
)
# ============================================================
# BORDERVISION AI
# UNIFIED CCTV INTRUSION PROCESSOR
# ============================================================

MODEL_PATH = "yolo11n.pt"

INPUT_VIDEO = "videos/test.mp4"

OUTPUT_DIR = "processed"
OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    "surveillance_output.mp4"
)

ALERT_DIR = "alerts"


# ============================================================
# RESTRICTED ZONE
# ============================================================

ZONE_X1 = 1250
ZONE_Y1 = 500

ZONE_X2 = 1750
ZONE_Y2 = 900


# ============================================================
# AI SETTINGS
# ============================================================

CONFIDENCE_THRESHOLD = 0.50

# Number of frames the zone must remain clear
# before the system is re-armed.
#
# At 30 FPS:
# 45 frames = 1.5 seconds
#
ZONE_CLEAR_FRAMES_REQUIRED = 45


# ============================================================
# CREATE DIRECTORIES
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ALERT_DIR, exist_ok=True)


# ============================================================
# DATABASE
# ============================================================

initialize_database()


# ============================================================
# START SYSTEM
# ============================================================

print()
print("======================================")
print("       BORDERVISION AI")
print("       INTRUSION PROCESSOR")
print("======================================")
print()


# ============================================================
# LOAD YOLO
# ============================================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded.")
print()


# ============================================================
# OPEN CCTV VIDEO
# ============================================================

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():

    print("ERROR: Could not open video.")

    exit()


width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30


total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)


print("Video information:")
print(f"  Input      : {INPUT_VIDEO}")
print(f"  Resolution : {width} x {height}")
print(f"  FPS        : {fps:.2f}")
print(f"  Frames     : {total_frames}")
print()


# ============================================================
# VIDEO WRITER
# ============================================================

fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)


if not writer.isOpened():

    print("ERROR: Could not create output video.")

    cap.release()

    exit()


# ============================================================
# INTRUSION STATE
# ============================================================

# False = system ready to detect a new intrusion
#
# True = an intrusion is currently active
#
# This is the important part that prevents:
#
# ID 268 → alert
# ID 332 → alert
# ID 336 → alert
#
# from becoming three events.
#
zone_alert_active = False


# Number of consecutive frames where
# nobody is inside the zone.
zone_clear_frames = 0


# ============================================================
# STATISTICS
# ============================================================

intrusion_count = 0

frame_number = 0


# ============================================================
# PROCESS VIDEO
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break


    frame_number += 1


    # ========================================================
    # YOLO TRACKING
    # ========================================================

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],          # PERSON ONLY
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )


    # ========================================================
    # DRAW RESTRICTED ZONE
    # ========================================================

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
        (ZONE_X1, max(ZONE_Y1 - 15, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )


    # ========================================================
    # FRAME STATE
    # ========================================================

    person_inside = False

    intrusion_track_id = None

    intrusion_confidence = 0.0

    intrusion_box = None


    # ========================================================
    # DETECTIONS
    # ========================================================

    boxes = results[0].boxes


    if boxes is not None and len(boxes) > 0:

        for box in boxes:

            # ------------------------------------------------
            # CONFIDENCE
            # ------------------------------------------------

            confidence = float(
                box.conf[0].item()
            )


            if confidence < CONFIDENCE_THRESHOLD:
                continue


            # ------------------------------------------------
            # CLASS
            # ------------------------------------------------

            class_id = int(
                box.cls[0].item()
            )


            # YOLO class 0 = person
            if class_id != 0:
                continue


            # ------------------------------------------------
            # TRACK ID
            # ------------------------------------------------

            track_id = None

            if box.id is not None:

                track_id = int(
                    box.id[0].item()
                )


            # ------------------------------------------------
            # BOUNDING BOX
            # ------------------------------------------------

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )


            center_x = int(
                (x1 + x2) / 2
            )

            center_y = int(
                (y1 + y2) / 2
            )


            # ------------------------------------------------
            # RESTRICTED ZONE CHECK
            # ------------------------------------------------

            inside_zone = (

                ZONE_X1 <= center_x <= ZONE_X2

                and

                ZONE_Y1 <= center_y <= ZONE_Y2

            )


            # =================================================
            # DRAW PERSON
            # =================================================

            if inside_zone:

                box_thickness = 3

            else:

                box_thickness = 2


            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                box_thickness
            )


            # ------------------------------------------------
            # PERSON LABEL
            # ------------------------------------------------

            if track_id is not None:

                label = (
                    f"PERSON "
                    f"ID:{track_id} "
                    f"{confidence * 100:.0f}%"
                )

            else:

                label = (
                    f"PERSON "
                    f"{confidence * 100:.0f}%"
                )


            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )


            # =================================================
            # PERSON INSIDE RESTRICTED ZONE
            # =================================================

            if inside_zone:

                person_inside = True


                # Keep information about one intruder
                # for the evidence image/database record.

                if intrusion_track_id is None:

                    intrusion_track_id = track_id

                    intrusion_confidence = confidence

                    intrusion_box = (
                        x1,
                        y1,
                        x2,
                        y2
                    )


    # ========================================================
    # INTRUSION STATE MACHINE
    # ========================================================

    if person_inside:

        # -----------------------------------------------
        # Someone is inside the restricted zone
        # -----------------------------------------------

        zone_clear_frames = 0


        # -----------------------------------------------
        # NEW INTRUSION
        # -----------------------------------------------

        if not zone_alert_active:

            zone_alert_active = True

            intrusion_count += 1


            # ============================================
            # CREATE EVIDENCE
            # ============================================

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )


            evidence_filename = (
                f"intrusion_"
                f"{intrusion_count}_"
                f"{timestamp}.jpg"
            )


            evidence_path = os.path.join(
                ALERT_DIR,
                evidence_filename
            )


            # Draw alert on evidence image first

            cv2.putText(
                frame,
                "!!! INTRUSION DETECTED !!!",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3
            )


            cv2.putText(
                frame,
                "SECURITY ALERT",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


            # Save evidence

            cv2.imwrite(
                evidence_path,
                frame
            )


            # ============================================
            # DATABASE PATH
            # ============================================

            database_evidence_path = (
                evidence_path.replace(
                    "\\",
                    "/"
                )
            )


            # ============================================
            # DATABASE INSERT
            # ============================================

            add_incident(
                event_type="INTRUSION",
                camera_id="CAM-01",
                object_type="PERSON",
                confidence=intrusion_confidence,
                evidence_path=database_evidence_path
            )


            # ============================================
            # TERMINAL ALERT
            # ============================================

            print()
            print(
                "======================================"
            )

            print(
                "🚨 NEW INTRUSION DETECTED"
            )

            print(
                "======================================"
            )

            print(
                f"Event ID   : {intrusion_count}"
            )

            if intrusion_track_id is not None:

                print(
                    f"Tracker ID : {intrusion_track_id}"
                )

            else:

                print(
                    "Tracker ID : N/A"
                )


            print(
                f"Confidence : "
                f"{intrusion_confidence:.2f}"
            )

            print(
                f"Evidence   : "
                f"{database_evidence_path}"
            )

            print(
                "======================================"
            )


    else:

        # =================================================
        # ZONE IS CLEAR
        # =================================================

        zone_clear_frames += 1


        # Once the zone has remained clear long enough,
        # allow the next person to create a new event.

        if (
            zone_alert_active
            and
            zone_clear_frames
            >= ZONE_CLEAR_FRAMES_REQUIRED
        ):

            zone_alert_active = False

            zone_clear_frames = 0


            print(
                "Zone clear - system re-armed."
            )


    # ========================================================
    # DISPLAY CURRENT STATUS
    # ========================================================

    if zone_alert_active:

        status_text = "🚨 INTRUSION ACTIVE"

    elif person_inside:

        status_text = "ZONE OCCUPIED"

    else:

        status_text = "ZONE CLEAR"


    cv2.putText(
        frame,
        status_text,
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    # ========================================================
    # ALERT BANNER
    # ========================================================

    if zone_alert_active:

        cv2.putText(
            frame,
            "!!! INTRUSION DETECTED !!!",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3
        )


    # ========================================================
    # CAMERA STATUS
    # ========================================================

    cv2.putText(
        frame,
        "CAM-01 | AI ACTIVE",
        (30, height - 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # ========================================================
    # BORDERVISION WATERMARK
    # ========================================================

    cv2.putText(
        frame,
        "BORDERVISION AI",
        (30, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # ========================================================
    # WRITE FRAME
    # ========================================================

    writer.write(frame)


    # ========================================================
    # PROGRESS
    # ========================================================

    if frame_number % 100 == 0:

        progress = (
            frame_number /
            total_frames
        ) * 100

        print(
            f"Processing: {progress:.1f}%"
        )


# ============================================================
# CLEANUP
# ============================================================

cap.release()

writer.release()


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("======================================")
print("VIDEO PROCESSING COMPLETE")
print("======================================")

print(
    f"Intrusion events : {intrusion_count}"
)

print(
    f"Output video     : {OUTPUT_VIDEO}"
)

print(
    f"Evidence folder  : {ALERT_DIR}"
)

print("======================================")