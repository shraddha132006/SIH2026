from ultralytics import YOLO

import cv2
import os
import json
import argparse
import numpy as np
import time

from datetime import datetime

from database import (
    initialize_database,
    create_intrusion,
    close_intrusion
)


# ============================================================
# PROJECT DIRECTORY
# ============================================================

PROJECT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--video",
    required=True,
    help="Input CCTV video"
)

parser.add_argument(
    "--zone",
    required=True,
    help="Restricted zone JSON file"
)

args = parser.parse_args()


# ============================================================
# ABSOLUTE PATHS
# ============================================================

INPUT_VIDEO = os.path.abspath(
    args.video
)

ZONE_CONFIG = os.path.abspath(
    args.zone
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "yolo11n.pt"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "processed"
)

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    "surveillance_output.mp4"
)

LIVE_FRAME = os.path.join(
    OUTPUT_DIR,
    "live_frame.jpg"
)

LIVE_FRAME_TEMP = os.path.join(
    OUTPUT_DIR,
    "live_frame.tmp.jpg"
)

ALERT_DIR = os.path.join(
    PROJECT_DIR,
    "alerts"
)


# ============================================================
# AI SETTINGS
# ============================================================

CONFIDENCE_THRESHOLD = 0.50

AI_FRAME_SKIP = 2

AI_IMAGE_SIZE = 640

ZONE_CLEAR_FRAMES_REQUIRED = 15


# ============================================================
# DIRECTORIES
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
# LOAD RESTRICTED POLYGON
# ============================================================

def load_zone(zone_path):

    if not os.path.isfile(
        zone_path
    ):

        print(
            "ERROR: Restricted zone file not found."
        )

        return []

    try:

        with open(
            zone_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(
                file
            )

        points = data.get(
            "points",
            []
        )

        converted_points = []

        for point in points:

            if len(point) >= 2:

                converted_points.append(
                    (
                        float(point[0]),
                        float(point[1])
                    )
                )

        return converted_points

    except Exception as e:

        print(
            f"ERROR loading restricted zone: {e}"
        )

        return []


# ============================================================
# LOAD ZONE
# ============================================================

ZONE_POINTS_NORMALIZED = load_zone(
    ZONE_CONFIG
)

if len(
    ZONE_POINTS_NORMALIZED
) < 3:

    print(
        "ERROR: Restricted polygon must "
        "contain at least 3 points."
    )

    raise SystemExit(1)


# ============================================================
# DATABASE
# ============================================================

initialize_database()


# ============================================================
# START
# ============================================================

print()
print(
    "======================================"
)
print(
    "       BORDERVISION AI"
)
print(
    "       FAST INTRUSION PROCESSOR"
)
print(
    "======================================"
)
print()

print(
    f"Input video : {INPUT_VIDEO}"
)

print(
    f"Zone config : {ZONE_CONFIG}"
)

print(
    f"Zone points : {len(ZONE_POINTS_NORMALIZED)}"
)

print()


# ============================================================
# VERIFY INPUT VIDEO
# ============================================================

if not os.path.isfile(
    INPUT_VIDEO
):

    print(
        f"ERROR: Input video does not exist:"
    )

    print(
        INPUT_VIDEO
    )

    raise SystemExit(1)


# ============================================================
# LOAD MODEL
# ============================================================

print(
    "Loading YOLO model..."
)

model = YOLO(
    MODEL_PATH
)

print(
    "YOLO model loaded."
)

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

    raise SystemExit(1)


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


print(
    "Video information:"
)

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
# CONVERT NORMALIZED ZONE
# ============================================================

zone_points = []

for normalized_x, normalized_y in ZONE_POINTS_NORMALIZED:

    video_x = int(
        normalized_x * width
    )

    video_y = int(
        normalized_y * height
    )

    video_x = max(
        0,
        min(
            video_x,
            width - 1
        )
    )

    video_y = max(
        0,
        min(
            video_y,
            height - 1
        )
    )

    zone_points.append(
        (
            video_x,
            video_y
        )
    )


# ============================================================
# CREATE POLYGON
# ============================================================

zone_polygon = np.array(
    zone_points,
    dtype=np.int32
)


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
    (
        width,
        height
    )
)

if not writer.isOpened():

    print(
        "ERROR: Could not create output video."
    )

    cap.release()

    raise SystemExit(1)


# ============================================================
# INTRUSION STATE
# ============================================================

zone_alert_active = False

zone_clear_frames = 0


# ============================================================
# ACTIVE INTRUSION
# ============================================================

active_intrusion_id = None

active_object_id = None

active_object_type = None

active_confidence = 0.0

entry_time = None

entry_frame = None

evidence_path = None


# ============================================================
# TRACKING
# ============================================================

previous_center = None

movement_distance = 0.0

movement_frames = 0


# ============================================================
# LAST AI DETECTION
# ============================================================

last_person_inside = False

last_track_id = None

last_confidence = 0.0

last_box = None

last_center = None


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


    if duration_seconds >= 10:

        return (
            "LOITERING",
            "HIGH",
            "Person remained inside the restricted "
            "zone for an extended period."
        )


    if average_movement < 3:

        return (
            "STATIONARY",
            "MEDIUM",
            "Person showed very limited movement "
            "inside the restricted zone."
        )


    if average_movement > 12:

        return (
            "RAPID_MOVEMENT",
            "HIGH",
            "Person moved rapidly through the "
            "restricted zone."
        )


    return (
        "TRANSITING",
        "LOW",
        "Person passed through the restricted "
        "zone without prolonged activity."
    )


# ============================================================
# DRAW RESTRICTED POLYGON
# ============================================================

def draw_restricted_zone(frame):

    cv2.polylines(
        frame,
        [
            zone_polygon
        ],
        True,
        (
            0,
            0,
            255
        ),
        3
    )

    overlay = frame.copy()

    cv2.fillPoly(
        overlay,
        [
            zone_polygon
        ],
        (
            0,
            0,
            255
        )
    )

    frame[:] = cv2.addWeighted(
        overlay,
        0.15,
        frame,
        0.85,
        0
    )

    first_point = zone_polygon[0]

    cv2.putText(
        frame,
        "RESTRICTED ZONE",
        (
            int(first_point[0]),
            max(
                int(first_point[1]) - 15,
                25
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (
            0,
            0,
            255
        ),
        2
    )


# ============================================================
# CHECK POINT INSIDE POLYGON
# ============================================================

def point_inside_zone(
    x,
    y
):

    result = cv2.pointPolygonTest(
        zone_polygon,
        (
            float(x),
            float(y)
        ),
        False
    )

    return result >= 0


# ============================================================
# SAFE LIVE FRAME WRITER
# ============================================================

def write_live_frame(frame):

    success = cv2.imwrite(
        LIVE_FRAME_TEMP,
        frame,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            75
        ]
    )

    if not success:
        return

    try:

        os.replace(
            LIVE_FRAME_TEMP,
            LIVE_FRAME
        )

    except Exception:

        pass


# ============================================================
# MAIN VIDEO LOOP
# ============================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:

            break


        frame_number += 1


        # ====================================================
        # DRAW RESTRICTED POLYGON
        # ====================================================

        draw_restricted_zone(
            frame
        )


        # ====================================================
        # RUN YOLO
        # ====================================================

        if (
            frame_number == 1
            or
            frame_number % AI_FRAME_SKIP == 0
        ):

            results = model.track(

                frame,

                persist=True,

                tracker="bytetrack.yaml",

                classes=[0],

                conf=CONFIDENCE_THRESHOLD,

                imgsz=AI_IMAGE_SIZE,

                verbose=False
            )


            # ------------------------------------------------
            # RESET CURRENT DETECTION
            # ------------------------------------------------

            current_person_inside = False

            current_track_id = None

            current_confidence = 0.0

            current_box = None

            current_center = None


            # ------------------------------------------------
            # DETECTIONS
            # ------------------------------------------------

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

                    if confidence < (
                        CONFIDENCE_THRESHOLD
                    ):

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
                        (
                            x1 +
                            x2
                        ) / 2
                    )

                    center_y = int(
                        (
                            y1 +
                            y2
                        ) / 2
                    )


                    # ------------------------------------------------
                    # POLYGON CHECK
                    # ------------------------------------------------

                    inside_zone = (
                        point_inside_zone(
                            center_x,
                            center_y
                        )
                    )


                    # ------------------------------------------------
                    # DRAW PERSON
                    # ------------------------------------------------

                    if inside_zone:

                        box_color = (
                            0,
                            0,
                            255
                        )

                        thickness = 3

                    else:

                        box_color = (
                            255,
                            255,
                            255
                        )

                        thickness = 2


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
                        box_color,
                        thickness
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
                        (
                            x1,
                            max(
                                y1 - 10,
                                20
                            ),
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        box_color,
                        2
                    )


                    # ------------------------------------------------
                    # PERSON CENTER
                    # ------------------------------------------------

                    cv2.circle(
                        frame,
                        (
                            center_x,
                            center_y
                        ),
                        5,
                        box_color,
                        -1
                    )


                    # =================================================
                    # PERSON INSIDE ZONE
                    # =================================================

                    if inside_zone:

                        current_person_inside = True


                        if current_track_id is None:

                            current_track_id = (
                                track_id
                            )

                            current_confidence = (
                                confidence
                            )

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
            # SAVE LAST DETECTION
            # ========================================================

            last_person_inside = (
                current_person_inside
            )

            last_track_id = (
                current_track_id
            )

            last_confidence = (
                current_confidence
            )

            last_box = (
                current_box
            )

            last_center = (
                current_center
            )


        # ========================================================
        # USE LAST AI RESULT
        # ========================================================

        person_inside = (
            last_person_inside
        )

        current_track_id = (
            last_track_id
        )

        current_confidence = (
            last_confidence
        )

        current_center = (
            last_center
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


                active_object_type = (
                    "PERSON"
                )

                active_confidence = (
                    current_confidence
                )


                # ------------------------------------------------
                # ENTRY TIME
                # ------------------------------------------------

                entry_time = datetime.now()

                entry_frame = (
                    frame_number
                )


                # ------------------------------------------------
                # MOVEMENT RESET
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
                    (
                        0,
                        0,
                        255
                    ),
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
                    (
                        0,
                        0,
                        255
                    ),
                    2
                )


                # ------------------------------------------------
                # SAVE EVIDENCE
                # ------------------------------------------------

                cv2.imwrite(
                    evidence_path,
                    frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        85
                    ]
                )


                database_evidence_path = (
                    evidence_path.replace(
                        "\\",
                        "/"
                    )
                )


                # ------------------------------------------------
                # DATABASE
                # ------------------------------------------------

                create_intrusion(

                    intrusion_id=(
                        active_intrusion_id
                    ),

                    event_type="INTRUSION",

                    camera_id="CAM-01",

                    object_type=(
                        active_object_type
                    ),

                    object_id=(
                        active_object_id
                    ),

                    confidence=(
                        active_confidence
                    ),

                    entry_time=(
                        entry_time.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    ),

                    evidence_path=(
                        database_evidence_path
                    )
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
                            (
                                dx * dx +
                                dy * dy
                            )
                            ** 0.5
                        )

                        movement_distance += (
                            distance
                        )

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
            # CLOSE INTRUSION
            # ====================================================

            if (
                zone_alert_active
                and
                zone_clear_frames
                >= ZONE_CLEAR_FRAMES_REQUIRED
            ):

                exit_time = (
                    datetime.now()
                )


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

                    intrusion_id=(
                        active_intrusion_id
                    ),

                    exit_time=(
                        exit_time.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    ),

                    duration_seconds=(
                        duration_seconds
                    ),

                    behavior=(
                        behavior
                    ),

                    situational_awareness=(
                        situational_awareness
                    ),

                    awareness_reason=(
                        awareness_reason
                    )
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
                # RESET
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


        # ========================================================
        # STATUS
        # ========================================================

        if zone_alert_active:

            status_text = (
                "🚨 INTRUSION ACTIVE"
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
            (
                255,
                255,
                255
            ),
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
            (
                255,
                255,
                255
            ),
            2
        )


        # ========================================================
        # LIVE FRAME
        # ========================================================

        write_live_frame(
            frame
        )


        # ========================================================
        # WRITE VIDEO
        # ========================================================

        writer.write(
            frame
        )


        # ========================================================
        # PROGRESS
        # ========================================================

        if frame_number % 100 == 0:

            if total_frames > 0:

                progress = (
                    frame_number /
                    total_frames
                ) * 100

                print(
                    f"Processing: {progress:.1f}%"
                )


finally:

    # ========================================================
    # VIDEO ENDED / CLEANUP INTRUSION
    # ========================================================

    if zone_alert_active:

        exit_time = (
            datetime.now()
        )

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

            intrusion_id=(
                active_intrusion_id
            ),

            exit_time=(
                exit_time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            ),

            duration_seconds=(
                duration_seconds
            ),

            behavior=(
                behavior
            ),

            situational_awareness=(
                situational_awareness
            ),

            awareness_reason=(
                awareness_reason
            )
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


    # ========================================================
    # RELEASE VIDEO
    # ========================================================

    cap.release()

    writer.release()

    # Give Windows/OpenCV a moment to release file handles.
    time.sleep(0.2)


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