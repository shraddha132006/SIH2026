from ultralytics import YOLO
import cv2
import os
from datetime import datetime

from database import (
    initialize_database,
    create_intrusion,
    close_intrusion
)


# ============================================================
# BORDERVISION AI
# CCTV INTRUSION PROCESSOR
# ============================================================

MODEL_PATH = "yolo11n.pt"

INPUT_VIDEO = "videos/test.mp4"

OUTPUT_DIR = "processed"

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    "surveillance_output.mp4"
)

LIVE_FRAME = os.path.join(
    OUTPUT_DIR,
    "live_frame.jpg"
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

ZONE_CLEAR_FRAMES_REQUIRED = 45


# ============================================================
# CREATE DIRECTORIES
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    ALERT_DIR,
    exist_ok=True
)


# ============================================================
# DATABASE
# ============================================================

initialize_database()


# ============================================================
# START
# ============================================================

print()
print("======================================")
print("       BORDERVISION AI")
print("       INTRUSION PROCESSOR")
print("======================================")
print()


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded.")
print()


# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(
    INPUT_VIDEO
)

if not cap.isOpened():

    print(
        "ERROR: Could not open video."
    )

    exit()


width = int(
    cap.get(
        cv2.CAP_PROP_FRAME_WIDTH
    )
)

height = int(
    cap.get(
        cv2.CAP_PROP_FRAME_HEIGHT
    )
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

if fps <= 0:

    fps = 30


total_frames = int(
    cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )
)


print("Video information:")
print(
    f"  Input      : {INPUT_VIDEO}"
)
print(
    f"  Resolution : {width} x {height}"
)
print(
    f"  FPS        : {fps:.2f}"
)
print(
    f"  Frames     : {total_frames}"
)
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

    print(
        "ERROR: Could not create output video."
    )

    cap.release()

    exit()


# ============================================================
# INTRUSION STATE
# ============================================================

zone_alert_active = False

zone_clear_frames = 0


# ============================================================
# ACTIVE INTRUSION INFORMATION
# ============================================================

active_intrusion_id = None

active_object_id = None

active_object_type = None

active_confidence = 0.0

entry_time = None

entry_frame = None

evidence_path = None


# ============================================================
# TRACKING INFORMATION
# ============================================================

# Stores the center position of the active object.

previous_center = None

movement_distance = 0.0

movement_frames = 0


# ============================================================
# STATISTICS
# ============================================================

intrusion_count = 0

frame_number = 0


# ============================================================
# BEHAVIOR ANALYSIS
# ============================================================

def analyze_behavior(
    duration_seconds,
    movement_distance,
    movement_frames
):

    if movement_frames > 0:

        average_movement = (
            movement_distance /
            movement_frames
        )

    else:

        average_movement = 0


    # --------------------------------------------
    # LOITERING
    # --------------------------------------------

    if duration_seconds >= 10:

        behavior = "LOITERING"

        awareness = "HIGH"

        reason = (
            "Person remained inside "
            "the restricted zone for "
            "an extended period."
        )

        return (
            behavior,
            awareness,
            reason
        )


    # --------------------------------------------
    # STATIONARY
    # --------------------------------------------

    if average_movement < 3:

        behavior = "STATIONARY"

        awareness = "MEDIUM"

        reason = (
            "Person showed very limited "
            "movement inside the restricted zone."
        )

        return (
            behavior,
            awareness,
            reason
        )


    # --------------------------------------------
    # FAST MOVEMENT
    # --------------------------------------------

    if average_movement > 12:

        behavior = "RAPID_MOVEMENT"

        awareness = "HIGH"

        reason = (
            "Person moved rapidly "
            "through the restricted zone."
        )

        return (
            behavior,
            awareness,
            reason
        )


    # --------------------------------------------
    # NORMAL TRANSIT
    # --------------------------------------------

    behavior = "TRANSITING"

    awareness = "LOW"

    reason = (
        "Person passed through the "
        "restricted zone without prolonged activity."
    )

    return (
        behavior,
        awareness,
        reason
    )


# ============================================================
# MAIN VIDEO LOOP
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
        classes=[0],
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )


    # ========================================================
    # DRAW RESTRICTED ZONE
    # ========================================================

    cv2.rectangle(
        frame,
        (
            ZONE_X1,
            ZONE_Y1
        ),
        (
            ZONE_X2,
            ZONE_Y2
        ),
        (0, 0, 255),
        3
    )


    cv2.putText(
        frame,
        "RESTRICTED ZONE",
        (
            ZONE_X1,
            max(
                ZONE_Y1 - 15,
                25
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )


    # ========================================================
    # FRAME STATE
    # ========================================================

    person_inside = False

    current_track_id = None

    current_confidence = 0.0

    current_box = None

    current_center = None


    # ========================================================
    # DETECTIONS
    # ========================================================

    boxes = results[0].boxes


    if (
        boxes is not None
        and
        len(boxes) > 0
    ):

        for box in boxes:

            confidence = float(
                box.conf[0].item()
            )


            if confidence < CONFIDENCE_THRESHOLD:

                continue


            class_id = int(
                box.cls[0].item()
            )


            # PERSON ONLY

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
            # ZONE CHECK
            # ------------------------------------------------

            inside_zone = (

                ZONE_X1 <= center_x <= ZONE_X2

                and

                ZONE_Y1 <= center_y <= ZONE_Y2

            )


            # ------------------------------------------------
            # DRAW PERSON
            # ------------------------------------------------

            thickness = (
                3
                if inside_zone
                else 2
            )


            cv2.rectangle(
                frame,
                (
                    x1,
                    y1
                ),
                (
                    x2,
                    y2
                ),
                (255, 255, 255),
                thickness
            )


            # ------------------------------------------------
            # LABEL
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
                (
                    x1,
                    max(
                        y1 - 10,
                        20
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )


            # =================================================
            # INSIDE ZONE
            # =================================================

            if inside_zone:

                person_inside = True


                # Select one object as
                # the active intrusion.

                if current_track_id is None:

                    current_track_id = track_id

                    current_confidence = confidence

                    current_box = (
                        x1,
                        y1,
                        x2,
                        y2
                    )

                    current_center = (
                        center_x,
                        center_y
                    )


    # ========================================================
    # INTRUSION DETECTED
    # ========================================================

    if person_inside:

        zone_clear_frames = 0


        # ====================================================
        # NEW INTRUSION
        # ====================================================

        if not zone_alert_active:

            zone_alert_active = True

            intrusion_count += 1


            # ------------------------------------------------
            # INTRUSION ID
            # ------------------------------------------------

            active_intrusion_id = (
                f"INTR-{intrusion_count:04d}"
            )


            # ------------------------------------------------
            # OBJECT ID
            # ------------------------------------------------

            if current_track_id is not None:

                active_object_id = (
                f"PERSON-{current_track_id}"
                )

            else:

                active_object_id = (
                f"PERSON-F{frame_number}"
                )


            active_object_type = "PERSON"

            active_confidence = (
                current_confidence
            )


            # ------------------------------------------------
            # ENTRY TIME
            # ------------------------------------------------

            entry_time = datetime.now()


            entry_frame = frame_number


            # ------------------------------------------------
            # RESET MOVEMENT
            # ------------------------------------------------

            previous_center = (
                current_center
            )

            movement_distance = 0.0

            movement_frames = 0


            # ------------------------------------------------
            # EVIDENCE
            # ------------------------------------------------

            timestamp = (
                entry_time.strftime(
                    "%Y%m%d_%H%M%S"
                )
            )


            evidence_filename = (
                f"{active_intrusion_id}_"
                f"{timestamp}.jpg"
            )


            evidence_path = os.path.join(
                ALERT_DIR,
                evidence_filename
            )


            # ------------------------------------------------
            # ALERT TEXT
            # ------------------------------------------------

            cv2.putText(
                frame,
                "!!! INTRUSION DETECTED !!!",
                (
                    30,
                    50
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3
            )


            cv2.putText(
                frame,
                (
                    f"{active_intrusion_id} | "
                    f"{active_object_id}"
                ),
                (
                    30,
                    90
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )


            # ------------------------------------------------
            # SAVE EVIDENCE
            # ------------------------------------------------

            cv2.imwrite(
                evidence_path,
                frame
            )


            database_evidence_path = (
                evidence_path.replace(
                    "\\",
                    "/"
                )
            )


            # ------------------------------------------------
            # DATABASE CREATE
            # ------------------------------------------------

            create_intrusion(

                intrusion_id=active_intrusion_id,

                event_type="INTRUSION",

                camera_id="CAM-01",

                object_type=active_object_type,

                object_id=active_object_id,

                confidence=active_confidence,

                entry_time=entry_time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

                evidence_path=database_evidence_path

            )


            # ------------------------------------------------
            # TERMINAL ALERT
            # ------------------------------------------------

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
                f"Intrusion ID : "
                f"{active_intrusion_id}"
            )

            print(
                f"Object ID    : "
                f"{active_object_id}"
            )

            print(
                f"Confidence   : "
                f"{active_confidence:.2f}"
            )

            print(
                f"Entry time   : "
                f"{entry_time.strftime('%H:%M:%S')}"
            )

            print(
                f"Evidence     : "
                f"{database_evidence_path}"
            )

            print(
                "Status       : ACTIVE"
            )

            print(
                "======================================"
            )


        # ====================================================
        # EXISTING INTRUSION
        # ====================================================

        else:

            # -----------------------------------------------
            # MOVEMENT ANALYSIS
            # -----------------------------------------------

            if current_center is not None:

                if previous_center is not None:

                    dx = (
                        current_center[0]
                        -
                        previous_center[0]
                    )

                    dy = (
                        current_center[1]
                        -
                        previous_center[1]
                    )

                    distance = (
                        (dx * dx + dy * dy)
                        ** 0.5
                    )

                    movement_distance += distance

                    movement_frames += 1


                previous_center = (
                    current_center
                )


    # ========================================================
    # ZONE CLEAR
    # ========================================================

    else:

        zone_clear_frames += 1


        # ====================================================
        # CLOSE ACTIVE INTRUSION
        # ====================================================

        if zone_alert_active:

            # Wait for a few clear frames so that
            # temporary detection loss doesn't close
            # the event immediately.

            if (
                zone_clear_frames
                >= ZONE_CLEAR_FRAMES_REQUIRED
            ):

                exit_time = datetime.now()


                # ------------------------------------------------
                # DURATION
                # ------------------------------------------------

                if entry_time is not None:

                    duration_seconds = (
                        exit_time -
                        entry_time
                    ).total_seconds()

                else:

                    duration_seconds = 0.0


                # ------------------------------------------------
                # BEHAVIOR
                # ------------------------------------------------

                (
                    behavior,
                    situational_awareness,
                    awareness_reason

                ) = analyze_behavior(

                    duration_seconds,

                    movement_distance,

                    movement_frames

                )


                # ------------------------------------------------
                # DATABASE UPDATE
                # ------------------------------------------------

                close_intrusion(

                    intrusion_id=active_intrusion_id,

                    exit_time=exit_time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    duration_seconds=duration_seconds,

                    behavior=behavior,

                    situational_awareness=situational_awareness,

                    awareness_reason=awareness_reason

                )


                # ------------------------------------------------
                # TERMINAL OUTPUT
                # ------------------------------------------------

                print()
                print(
                    "======================================"
                )

                print(
                    "✅ INTRUSION CLOSED"
                )

                print(
                    "======================================"
                )

                print(
                    f"Intrusion ID : "
                    f"{active_intrusion_id}"
                )

                print(
                    f"Object ID    : "
                    f"{active_object_id}"
                )

                print(
                    f"Exit time    : "
                    f"{exit_time.strftime('%H:%M:%S')}"
                )

                print(
                    f"Duration     : "
                    f"{duration_seconds:.1f} seconds"
                )

                print(
                    f"Behavior     : "
                    f"{behavior}"
                )

                print(
                    f"Awareness    : "
                    f"{situational_awareness}"
                )

                print(
                    f"Reason       : "
                    f"{awareness_reason}"
                )

                print(
                    "Status       : CLOSED"
                )

                print(
                    "======================================"
                )


                # ------------------------------------------------
                # RESET STATE
                # ------------------------------------------------

                zone_alert_active = False

                zone_clear_frames = 0

                active_intrusion_id = None

                active_object_id = None

                active_object_type = None

                active_confidence = 0.0

                entry_time = None

                entry_frame = None

                evidence_path = None

                previous_center = None

                movement_distance = 0.0

                movement_frames = 0


            # ====================================================
            # NORMAL CLEAR STATE
            # ====================================================

            if not zone_alert_active:

                zone_clear_frames = min(
                    zone_clear_frames,
                    ZONE_CLEAR_FRAMES_REQUIRED
                )


    # ========================================================
    # STATUS
    # ========================================================

    if zone_alert_active:

        status_text = (
            "INTRUSION ACTIVE"
        )

        status_color = (
            0,
            0,
            255
        )

    else:

        status_text = (
            "ZONE CLEAR"
        )

        status_color = (
            0,
            255,
            0
        )


    cv2.putText(
        frame,
        status_text,
        (
            30,
            130
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )


    # ========================================================
    # CAMERA STATUS
    # ========================================================

    cv2.putText(
        frame,
        "CAM-01 | AI ACTIVE",
        (
            30,
            height - 60
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # ========================================================
    # WATERMARK
    # ========================================================

    cv2.putText(
        frame,
        "BORDERVISION AI",
        (
            30,
            height - 25
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )
    # ========================================================
    # UPDATE LIVE DASHBOARD FRAME
    # ========================================================

    cv2.imwrite(
    LIVE_FRAME,
    frame,
    [cv2.IMWRITE_JPEG_QUALITY, 85]
    )

    # ========================================================
    # WRITE FRAME
    # ========================================================

    writer.write(
        frame
    )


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
# VIDEO ENDED
# ============================================================

# If the video ends while somebody is still
# inside the zone, finalize that intrusion.

if zone_alert_active:

    exit_time = datetime.now()


    if entry_time is not None:

        duration_seconds = (
            exit_time -
            entry_time
        ).total_seconds()

    else:

        duration_seconds = 0.0


    (
        behavior,
        situational_awareness,
        awareness_reason

    ) = analyze_behavior(

        duration_seconds,

        movement_distance,

        movement_frames

    )


    close_intrusion(

        intrusion_id=active_intrusion_id,

        exit_time=exit_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        duration_seconds=duration_seconds,

        behavior=behavior,

        situational_awareness=situational_awareness,

        awareness_reason=awareness_reason

    )


    print()
    print(
        "======================================"
    )

    print(
        "VIDEO ENDED - INTRUSION FINALIZED"
    )

    print(
        "======================================"
    )

    print(
        f"Intrusion ID : "
        f"{active_intrusion_id}"
    )

    print(
        f"Duration     : "
        f"{duration_seconds:.1f} seconds"
    )

    print(
        f"Behavior     : "
        f"{behavior}"
    )

    print(
        f"Awareness    : "
        f"{situational_awareness}"
    )

    print(
        "======================================"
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
print(
    "======================================"
)

print(
    "VIDEO PROCESSING COMPLETE"
)

print(
    "======================================"
)

print(
    f"Intrusion events : "
    f"{intrusion_count}"
)

print(
    f"Output video     : "
    f"{OUTPUT_VIDEO}"
)

print(
    f"Evidence folder  : "
    f"{ALERT_DIR}"
)

print(
    "======================================"
)