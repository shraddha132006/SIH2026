import streamlit as st
import sqlite3
import os
import pandas as pd
import subprocess
import sys
import time
import json
import cv2
import uuid
import shutil
import hashlib

from PIL import Image
from streamlit_drawable_canvas import st_canvas


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATABASE_NAME = os.path.join(
    PROJECT_DIR,
    "bordervision.db"
)

PROCESS_SCRIPT = os.path.join(
    PROJECT_DIR,
    "process_video.py"
)

VIDEOS_DIR = os.path.join(
    PROJECT_DIR,
    "videos"
)

PROCESSED_DIR = os.path.join(
    PROJECT_DIR,
    "processed"
)

ALERT_DIR = os.path.join(
    PROJECT_DIR,
    "alerts"
)

ZONE_CONFIG_PATH = os.path.join(
    PROJECT_DIR,
    "restricted_zone.json"
)

LIVE_FRAME_PATH = os.path.join(
    PROCESSED_DIR,
    "live_frame.jpg"
)

FINAL_VIDEO_PATH = os.path.join(
    PROCESSED_DIR,
    "surveillance_output.mp4"
)

DEFAULT_VIDEO = os.path.join(
    VIDEOS_DIR,
    "test.mp4"
)


# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="BorderVision AI",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

os.makedirs(
    VIDEOS_DIR,
    exist_ok=True
)

os.makedirs(
    PROCESSED_DIR,
    exist_ok=True
)

os.makedirs(
    ALERT_DIR,
    exist_ok=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "process" not in st.session_state:
    st.session_state.process = None

if "surveillance_started" not in st.session_state:
    st.session_state.surveillance_started = False

if "selected_video" not in st.session_state:
    if os.path.isfile(DEFAULT_VIDEO):
        st.session_state.selected_video = DEFAULT_VIDEO
    else:
        st.session_state.selected_video = None

if "zone_editor_open" not in st.session_state:
    st.session_state.zone_editor_open = False

if "zone_points" not in st.session_state:
    st.session_state.zone_points = []

if "saved_zone_points" not in st.session_state:
    st.session_state.saved_zone_points = []

if "zone_changed" not in st.session_state:
    st.session_state.zone_changed = False

if "uploaded_video_path" not in st.session_state:
    st.session_state.uploaded_video_path = None

if "uploaded_video_hash" not in st.session_state:
    st.session_state.uploaded_video_hash = None

if "show_close_confirmation" not in st.session_state:
    st.session_state.show_close_confirmation = False


# ============================================================
# DATABASE
# ============================================================

def get_incidents():

    if not os.path.exists(DATABASE_NAME):
        return pd.DataFrame()

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    query = """
        SELECT
            id,
            intrusion_id,
            event_type,
            camera_id,
            object_type,
            object_id,
            confidence,
            timestamp,
            entry_time,
            exit_time,
            duration_seconds,
            behavior,
            situational_awareness,
            awareness_reason,
            evidence_path,
            status
        FROM incidents
        ORDER BY id DESC
    """

    try:

        df = pd.read_sql_query(
            query,
            connection
        )

    except Exception:

        df = pd.DataFrame()

    connection.close()

    return df


# ============================================================
# CLEAR DATABASE
# ============================================================

def clear_incidents():

    if not os.path.exists(
        DATABASE_NAME
    ):
        return

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()

    cursor.execute(
        "DELETE FROM incidents"
    )

    connection.commit()
    connection.close()


# ============================================================
# LOAD SAVED ZONE
# ============================================================

def load_saved_zone():

    if not os.path.exists(
        ZONE_CONFIG_PATH
    ):
        return []

    try:

        with open(
            ZONE_CONFIG_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        points = data.get(
            "points",
            []
        )

        return points

    except Exception:

        return []


# ============================================================
# SAVE ZONE
# ============================================================

def save_zone(points):

    data = {
        "points": points
    }

    temp_path = ZONE_CONFIG_PATH + ".tmp"

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )

    os.replace(
        temp_path,
        ZONE_CONFIG_PATH
    )


# ============================================================
# GET VIDEO FRAME
# ============================================================

def get_video_frame(video_path):

    if not video_path:
        return None

    if not os.path.isfile(video_path):
        return None

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():
        cap.release()
        return None

    ret, frame = cap.read()

    cap.release()

    if not ret or frame is None:
        return None

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    return Image.fromarray(
        frame
    )


# ============================================================
# SAFE VIDEO UPLOAD
# ============================================================

# ============================================================
# VIDEO UPLOAD
# ============================================================

def handle_video_upload():

    uploaded_file = st.file_uploader(
        "Upload CCTV video",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv"
        ],
        key="video_uploader"
    )

    if uploaded_file is None:
        return

    # --------------------------------------------------------
    # Make sure videos directory exists
    # --------------------------------------------------------

    os.makedirs(
        VIDEOS_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Read uploaded file
    # --------------------------------------------------------

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        st.error("Uploaded video is empty.")
        return

    # --------------------------------------------------------
    # Create hash of uploaded file
    #
    # This is important because Streamlit reruns the script
    # during automatic refresh. Without this check the same
    # uploaded file gets saved again on every rerun.
    # --------------------------------------------------------

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    # --------------------------------------------------------
    # If this exact upload was already processed, DO NOTHING
    # --------------------------------------------------------

    if (
        st.session_state.uploaded_video_hash
        == file_hash
        and
        st.session_state.uploaded_video_path
        and
        os.path.exists(
            st.session_state.uploaded_video_path
        )
    ):

        return

    # --------------------------------------------------------
    # Original filename
    # --------------------------------------------------------

    original_name = os.path.basename(
        uploaded_file.name
    )

    # --------------------------------------------------------
    # Remove unsafe characters from filename
    # --------------------------------------------------------

    safe_name = "".join(
        character
        for character in original_name
        if character.isalnum()
        or character in (
            ".",
            "_",
            "-"
        )
    )

    if not safe_name:
        safe_name = "uploaded_video.mp4"

    # --------------------------------------------------------
    # Destination
    #
    # IMPORTANT:
    # Use the original filename if it doesn't already exist.
    # If it exists, check whether it is actually the same file.
    # --------------------------------------------------------

    upload_path = os.path.join(
        VIDEOS_DIR,
        safe_name
    )

    # --------------------------------------------------------
    # Check existing file
    # --------------------------------------------------------

    if os.path.exists(upload_path):

        try:

            with open(
                upload_path,
                "rb"
            ) as existing_file:

                existing_bytes = (
                    existing_file.read()
                )

            existing_hash = hashlib.sha256(
                existing_bytes
            ).hexdigest()

        except Exception:

            existing_hash = None

        # ----------------------------------------------------
        # Same video already exists
        # ----------------------------------------------------

        if existing_hash == file_hash:

            st.session_state.selected_video = (
                upload_path
            )

            st.session_state.uploaded_video_path = (
                upload_path
            )

            st.session_state.uploaded_video_hash = (
                file_hash
            )

            return

        # ----------------------------------------------------
        # Different video with same filename
        # ----------------------------------------------------

        base_name, extension = os.path.splitext(
            safe_name
        )

        counter = 2

        while os.path.exists(
            upload_path
        ):

            new_name = (
                f"{base_name}_{counter}"
                f"{extension}"
            )

            upload_path = os.path.join(
                VIDEOS_DIR,
                new_name
            )

            counter += 1

    # --------------------------------------------------------
    # SAVE FILE
    # --------------------------------------------------------

    try:

        with open(
            upload_path,
            "wb"
        ) as file:

            file.write(
                file_bytes
            )

    except PermissionError:

        st.error(
            "❌ Windows denied access to the video file. "
            "Make sure the video is not open in another "
            "program and try again."
        )

        return

    except Exception as e:

        st.error(
            f"❌ Could not save uploaded video: {e}"
        )

        return

    # --------------------------------------------------------
    # Save state
    # --------------------------------------------------------

    st.session_state.selected_video = (
        upload_path
    )

    st.session_state.uploaded_video_path = (
        upload_path
    )

    st.session_state.uploaded_video_hash = (
        file_hash
    )

    # --------------------------------------------------------
    # Reset zone editor for new video
    # --------------------------------------------------------

    st.session_state.zone_editor_open = False

    st.session_state.zone_points = []

    st.session_state.zone_changed = False

    st.success(
        f"✅ Video loaded: {os.path.basename(upload_path)}"
    )


# ============================================================
# GET AVAILABLE VIDEOS
# ============================================================

def get_available_videos():

    os.makedirs(
        VIDEOS_DIR,
        exist_ok=True
    )

    videos = []

    for filename in os.listdir(
        VIDEOS_DIR
    ):

        if filename.lower().endswith(
            (
                ".mp4",
                ".avi",
                ".mov",
                ".mkv"
            )
        ):

            full_path = os.path.join(
                VIDEOS_DIR,
                filename
            )

            if os.path.isfile(full_path):

                videos.append(
                    filename
                )

    return sorted(
        videos
    )


# ============================================================
# START PROCESSOR
# ============================================================

def start_processor():

    if not os.path.isfile(
        PROCESS_SCRIPT
    ):

        st.error(
            "process_video.py not found."
        )

        return False

    selected_video = (
        st.session_state.selected_video
    )

    if not selected_video:

        st.error(
            "Please select a video first."
        )

        return False

    selected_video = os.path.abspath(
        selected_video
    )

    if not os.path.isfile(
        selected_video
    ):

        st.error(
            f"Video file not found:\n{selected_video}"
        )

        return False

    zone_points = (
        st.session_state.saved_zone_points
    )

    if len(zone_points) < 3:

        st.error(
            "Please create and save a restricted "
            "polygon with at least 3 points."
        )

        return False

    os.makedirs(
        PROCESSED_DIR,
        exist_ok=True
    )

    os.makedirs(
        ALERT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Remove old live frame
    # --------------------------------------------------------

    if os.path.exists(
        LIVE_FRAME_PATH
    ):

        try:
            os.remove(
                LIVE_FRAME_PATH
            )
        except Exception:
            pass

    # --------------------------------------------------------
    # Remove old final video
    # --------------------------------------------------------

    if os.path.exists(
        FINAL_VIDEO_PATH
    ):

        try:
            os.remove(
                FINAL_VIDEO_PATH
            )
        except Exception:
            pass

    # --------------------------------------------------------
    # Save zone
    # --------------------------------------------------------

    save_zone(
        zone_points
    )

    # --------------------------------------------------------
    # Start processor
    # --------------------------------------------------------

    try:

        process = subprocess.Popen(
            [
                sys.executable,
                PROCESS_SCRIPT,
                "--video",
                selected_video,
                "--zone",
                os.path.abspath(
                    ZONE_CONFIG_PATH
                )
            ],
            cwd=PROJECT_DIR
        )

        st.session_state.process = process

        st.session_state.surveillance_started = True

        return True

    except Exception as e:

        st.error(
            f"Could not start AI processor: {e}"
        )

        return False


# ============================================================
# STOP PROCESSOR
# ============================================================

def stop_processor():

    process = (
        st.session_state.process
    )

    if process is not None:

        try:

            process.terminate()

            try:

                process.wait(
                    timeout=5
                )

            except subprocess.TimeoutExpired:

                process.kill()

        except Exception:
            pass

    st.session_state.process = None

    st.session_state.surveillance_started = False


# ============================================================
# PROCESS STATUS
# ============================================================

process = (
    st.session_state.process
)

processing = False

if process is not None:

    if process.poll() is None:

        processing = True

    else:

        processing = False

        st.session_state.process = None

        st.session_state.surveillance_started = False


# ============================================================
# INITIAL LOAD OF SAVED ZONE
# ============================================================

if not st.session_state.saved_zone_points:

    st.session_state.saved_zone_points = (
        load_saved_zone()
    )


# ============================================================
# HEADER
# ============================================================

header1, header2 = st.columns(
    [4, 1]
)

with header1:

    st.title(
        "🛡️ BorderVision AI"
    )

    st.caption(
        "Intelligent Border Surveillance & "
        "Intrusion Detection System"
    )

with header2:

    if st.button(
        "🗑️ Clear Data",
        use_container_width=True
    ):

        clear_incidents()

        st.success(
            "Incident database cleared."
        )

        time.sleep(0.5)

        st.rerun()


st.divider()


# ============================================================
# VIDEO & RESTRICTED AREA CONFIGURATION
# ============================================================

st.subheader(
    "🎥 Video & Restricted Area Configuration"
)

if processing:

    st.warning(
        "⚠️ Stop surveillance before changing "
        "the video or restricted area."
    )

else:

    video_col, zone_col = st.columns(
        [1, 1]
    )

    # ========================================================
    # VIDEO SELECTION
    # ========================================================

    with video_col:

        st.markdown(
            "### 📹 Select CCTV Video"
        )

        handle_video_upload()

        available_videos = (
            get_available_videos()
        )

        if available_videos:

            current_selected = (
                st.session_state.selected_video
            )

            current_filename = (
                os.path.basename(
                    current_selected
                )
                if current_selected
                else ""
            )

            if current_filename not in available_videos:

                current_filename = (
                    available_videos[0]
                )

                st.session_state.selected_video = (
                    os.path.join(
                        VIDEOS_DIR,
                        current_filename
                    )
                )

            selected_filename = st.selectbox(
                "Available videos",
                available_videos,
                index=available_videos.index(
                    current_filename
                ),
                key="video_selector"
            )

            selected_path = os.path.abspath(
                os.path.join(
                    VIDEOS_DIR,
                    selected_filename
                )
            )

            if selected_path != (
                st.session_state.selected_video
            ):

                st.session_state.selected_video = (
                    selected_path
                )

                st.session_state.zone_editor_open = (
                    False
                )

                st.session_state.zone_points = []

                st.session_state.saved_zone_points = []

                st.session_state.zone_changed = False

                st.rerun()

        else:

            st.info(
                "No videos found. Upload a CCTV video."
            )


    # ========================================================
    # VIDEO INFORMATION
    # ========================================================

    if (
        st.session_state.selected_video
        and
        os.path.isfile(
            st.session_state.selected_video
        )
    ):

        frame = get_video_frame(
            st.session_state.selected_video
        )

        if frame is not None:

            st.image(
                frame,
                caption="Selected CCTV Video — First Frame",
                use_container_width=True
            )

        else:

            st.warning(
                "Could not read the first frame of this video."
            )


    # ========================================================
    # ZONE EDITOR CONTROL
    # ========================================================

    with zone_col:

        st.markdown(
            "### 🔷 Restricted Area"
        )

        saved_points = (
            st.session_state.saved_zone_points
        )

        if len(saved_points) >= 3:

            st.success(
                f"✅ Restricted polygon saved "
                f"({len(saved_points)} points)"
            )

        else:

            st.warning(
                "⚠️ No valid restricted polygon saved."
            )

        st.write(
            "Click points on the video to define "
            "a polygon of any shape."
        )

        if st.button(
            "✏️ Open Zone Editor",
            use_container_width=True
        ):

            if (
                st.session_state.selected_video
                and
                os.path.isfile(
                    st.session_state.selected_video
                )
            ):

                st.session_state.zone_editor_open = True

                st.session_state.zone_points = (
                    list(
                        st.session_state.saved_zone_points
                    )
                )

                st.session_state.zone_changed = False

                st.session_state.show_close_confirmation = False

                st.rerun()

            else:

                st.error(
                    "Please select a video first."
                )


# ============================================================
# ZONE EDITOR
# ============================================================

if (
    st.session_state.zone_editor_open
    and
    not processing
):

    st.divider()

    st.subheader(
        "✏️ Restricted Area Editor"
    )

    st.info(
        "Click points on the video. "
        "Use at least 3 points. "
        "The points are connected in the order "
        "you select them."
    )

    frame = get_video_frame(
        st.session_state.selected_video
    )

    if frame is not None:

        original_width, original_height = (
            frame.size
        )

        canvas_width = min(
            900,
            original_width
        )

        scale = (
            canvas_width /
            original_width
        )

        canvas_height = max(
            1,
            int(
                original_height *
                scale
            )
        )

        display_frame = frame.resize(
            (
                canvas_width,
                canvas_height
            )
        )

        # ----------------------------------------------------
        # CANVAS
        # ----------------------------------------------------

        canvas_result = st_canvas(

            fill_color="rgba(255, 0, 0, 0.20)",

            stroke_width=3,

            stroke_color="#ff0000",

            background_image=display_frame,

            update_streamlit=True,

            height=canvas_height,

            width=canvas_width,

            drawing_mode="point",

            point_display_radius=7,

            key="zone_canvas"

        )

        # ----------------------------------------------------
        # EXTRACT POINTS
        # ----------------------------------------------------

        if canvas_result.json_data is not None:

            objects = (
                canvas_result
                .json_data
                .get(
                    "objects",
                    []
                )
            )

            new_points = []

            for obj in objects:

                if (
                    "left" in obj
                    and
                    "top" in obj
                ):

                    x = float(
                        obj["left"]
                    )

                    y = float(
                        obj["top"]
                    )

                    normalized_x = (
                        x /
                        canvas_width
                    )

                    normalized_y = (
                        y /
                        canvas_height
                    )

                    normalized_x = max(
                        0.0,
                        min(
                            1.0,
                            normalized_x
                        )
                    )

                    normalized_y = max(
                        0.0,
                        min(
                            1.0,
                            normalized_y
                        )
                    )

                    new_points.append(
                        [
                            normalized_x,
                            normalized_y
                        ]
                    )

            if new_points != (
                st.session_state.zone_points
            ):

                st.session_state.zone_points = (
                    new_points
                )

                st.session_state.zone_changed = True

        # ----------------------------------------------------
        # POINT INFORMATION
        # ----------------------------------------------------

        points = (
            st.session_state.zone_points
        )

        st.write(
            f"📍 Points selected: **{len(points)}**"
        )

        if len(points) >= 3:

            st.success(
                "✅ Valid polygon. You can save it."
            )

        else:

            st.warning(
                "Select at least 3 points."
            )

        # ----------------------------------------------------
        # BUTTONS
        # ----------------------------------------------------

        editor1, editor2, editor3 = st.columns(
            3
        )

        # ====================================================
        # SAVE
        # ====================================================

        with editor1:

            if st.button(
                "💾 SAVE RESTRICTED AREA",
                use_container_width=True,
                type="primary"
            ):

                if len(points) < 3:

                    st.error(
                        "A polygon needs at least 3 points."
                    )

                else:

                    save_zone(
                        points
                    )

                    st.session_state.saved_zone_points = (
                        list(points)
                    )

                    st.session_state.zone_changed = False

                    st.session_state.zone_editor_open = False

                    st.session_state.show_close_confirmation = False

                    st.success(
                        "✅ Restricted area saved."
                    )

                    time.sleep(0.5)

                    st.rerun()

        # ====================================================
        # RESET
        # ====================================================

        with editor2:

            if st.button(
                "🔄 RESET POINTS",
                use_container_width=True
            ):

                st.session_state.zone_points = []

                st.session_state.zone_changed = True

                st.rerun()

        # ====================================================
        # CLOSE
        # ====================================================

        with editor3:

            if st.button(
                "❌ CLOSE EDITOR",
                use_container_width=True
            ):

                if st.session_state.zone_changed:

                    st.session_state.show_close_confirmation = True

                else:

                    st.session_state.zone_editor_open = False

                    st.rerun()

        # ====================================================
        # SAVE / DISCARD / CANCEL
        # ====================================================

        if st.session_state.get(
            "show_close_confirmation",
            False
        ):

            st.warning(
                "⚠️ You have unsaved restricted-area "
                "changes. What do you want to do?"
            )

            confirm1, confirm2, confirm3 = st.columns(
                3
            )

            with confirm1:

                if st.button(
                    "💾 Save Changes",
                    use_container_width=True
                ):

                    if len(
                        st.session_state.zone_points
                    ) < 3:

                        st.error(
                            "The polygon needs at least 3 points."
                        )

                    else:

                        save_zone(
                            st.session_state.zone_points
                        )

                        st.session_state.saved_zone_points = (
                            list(
                                st.session_state.zone_points
                            )
                        )

                        st.session_state.zone_changed = False

                        st.session_state.zone_editor_open = False

                        st.session_state.show_close_confirmation = False

                        st.rerun()

            with confirm2:

                if st.button(
                    "🗑️ Discard Changes",
                    use_container_width=True
                ):

                    st.session_state.zone_points = (
                        list(
                            st.session_state.saved_zone_points
                        )
                    )

                    st.session_state.zone_changed = False

                    st.session_state.zone_editor_open = False

                    st.session_state.show_close_confirmation = False

                    st.rerun()

            with confirm3:

                if st.button(
                    "↩️ Cancel",
                    use_container_width=True
                ):

                    st.session_state.show_close_confirmation = False

                    st.rerun()


st.divider()


# ============================================================
# SURVEILLANCE CONTROL
# ============================================================

st.subheader(
    "🎛️ Surveillance Control"
)

control1, control2, control3 = st.columns(
    3
)


# ============================================================
# START
# ============================================================

with control1:

    if not processing:

        if st.button(
            "▶️ START SURVEILLANCE",
            use_container_width=True,
            type="primary"
        ):

            clear_incidents()

            started = start_processor()

            if started:

                time.sleep(0.5)

                st.rerun()

    else:

        st.success(
            "🟢 AI PROCESSING ACTIVE"
        )


# ============================================================
# STOP
# ============================================================

with control2:

    if processing:

        if st.button(
            "⏹️ STOP SURVEILLANCE",
            use_container_width=True
        ):

            stop_processor()

            st.rerun()

    else:

        st.info(
            "System Ready"
        )


# ============================================================
# REFRESH
# ============================================================

with control3:

    if st.button(
        "🔄 REFRESH",
        use_container_width=True
    ):

        st.rerun()


st.divider()


# ============================================================
# SYSTEM STATUS
# ============================================================

st.subheader(
    "🟢 System Status"
)

status1, status2, status3 = st.columns(
    3
)

with status1:

    if processing:

        st.success(
            "🟢 BorderVision AI Processing"
        )

    else:

        st.info(
            "⚪ System Standby"
        )

with status2:

    video_name = (
        os.path.basename(
            st.session_state.selected_video
        )
        if st.session_state.selected_video
        else "No video"
    )

    st.info(
        f"📹 CAM-01 — {video_name}"
    )

with status3:

    incidents_status = get_incidents()

    if len(incidents_status) > 0:

        latest_status = (
            incidents_status.iloc[0]
        )

        if latest_status["status"] == "ACTIVE":

            st.error(
                "🚨 INTRUSION ACTIVE"
            )

        else:

            st.warning(
                "⚠️ INTRUSION RECORDED"
            )

    else:

        st.success(
            "🟢 ZONE CLEAR"
        )


st.divider()


# ============================================================
# LOAD INCIDENTS
# ============================================================

incidents = get_incidents()


# ============================================================
# METRICS
# ============================================================

total_incidents = len(
    incidents
)

if len(incidents) > 0:

    active_incidents = len(
        incidents[
            incidents["status"] == "ACTIVE"
        ]
    )

    closed_incidents = len(
        incidents[
            incidents["status"] == "CLOSED"
        ]
    )

else:

    active_incidents = 0
    closed_incidents = 0


metric1, metric2, metric3, metric4 = st.columns(
    4
)

with metric1:

    st.metric(
        "📹 Cameras",
        1
    )

with metric2:

    st.metric(
        "🚨 Total Intrusions",
        total_incidents
    )

with metric3:

    st.metric(
        "⚠️ Active Alerts",
        active_incidents
    )

with metric4:

    st.metric(
        "✅ Closed Events",
        closed_incidents
    )


st.divider()


# ============================================================
# AI SURVEILLANCE FEED
# ============================================================

st.subheader(
    "📹 AI Surveillance Feed"
)

if processing:

    if os.path.isfile(LIVE_FRAME_PATH):

        try:

            with open(
                LIVE_FRAME_PATH,
                "rb"
            ) as image_file:

                image_bytes = image_file.read()

            if len(image_bytes) > 100:

                # Verify JPEG before giving it to Streamlit.
                Image.open(
                    __import__("io").BytesIO(
                        image_bytes
                    )
                ).verify()

                st.image(
                    image_bytes,
                    caption="CAM-01 — Live AI Processing",
                    use_container_width=True
                )

                st.info(
                    "🤖 AI is processing the CCTV footage..."
                )

            else:

                st.info(
                    "⏳ Updating AI camera frame..."
                )

        except Exception:

            st.info(
                "⏳ Updating AI camera frame..."
            )

    else:

        st.info(
            "⏳ Starting AI camera..."
        )


elif os.path.isfile(
    FINAL_VIDEO_PATH
):

    st.video(
        FINAL_VIDEO_PATH,
        autoplay=True,
        loop=False
    )

    st.success(
        "✅ AI processing complete."
    )

else:

    st.info(
        "📹 Configure the video and restricted "
        "area, then press START SURVEILLANCE."
    )


st.divider()


# ============================================================
# SECURITY MONITORING
# ============================================================

st.subheader(
    "🚨 Security Monitoring"
)

if len(incidents) == 0:

    if processing:

        st.success(
            "🟢 ZONE CLEAR — AI monitoring active."
        )

    else:

        st.info(
            "🟢 No intrusion detected."
        )

else:

    latest = incidents.iloc[0]

    if latest["status"] == "ACTIVE":

        st.error(
            "🚨 INTRUSION DETECTED — "
            "SECURITY ALERT ACTIVE"
        )

    elif latest["status"] == "CLOSED":

        st.warning(
            "⚠️ INTRUSION EVENT CLOSED"
        )

    else:

        st.info(
            "Security event recorded."
        )

    alert1, alert2 = st.columns(
        [1.3, 1]
    )

    # ========================================================
    # EVIDENCE
    # ========================================================

    with alert1:

        evidence_path = latest[
            "evidence_path"
        ]

        if (
            evidence_path
            and
            str(evidence_path).strip()
        ):

            evidence_path = str(
                evidence_path
            ).replace(
                "\\",
                "/"
            )

            if os.path.isabs(
                evidence_path
            ):

                full_evidence_path = (
                    evidence_path
                )

            else:

                full_evidence_path = os.path.join(
                    PROJECT_DIR,
                    evidence_path
                )

            full_evidence_path = os.path.normpath(
                full_evidence_path
            )

            if os.path.isfile(
                full_evidence_path
            ):

                try:

                    with open(
                        full_evidence_path,
                        "rb"
                    ) as evidence_file:

                        evidence_bytes = (
                            evidence_file.read()
                        )

                    st.image(
                        evidence_bytes,
                        caption="📸 Intrusion Evidence",
                        use_container_width=True
                    )

                except Exception:

                    st.warning(
                        "Could not load evidence image."
                    )

            else:

                st.error(
                    f"Evidence not found: "
                    f"{full_evidence_path}"
                )

        else:

            st.warning(
                "No evidence image available."
            )

    # ========================================================
    # INTRUSION DETAILS
    # ========================================================

    with alert2:

        st.markdown(
            "### 🚨 Intrusion Details"
        )

        st.write(
            f"**Intrusion ID:** "
            f"{latest['intrusion_id']}"
        )

        st.write(
            f"**Object ID:** "
            f"{latest['object_id']}"
        )

        st.write(
            f"**Object Type:** "
            f"{latest['object_type']}"
        )

        confidence = latest[
            "confidence"
        ]

        if pd.notna(
            confidence
        ):

            st.write(
                f"**Confidence:** "
                f"{confidence * 100:.1f}%"
            )

        st.write(
            f"**Camera:** "
            f"{latest['camera_id']}"
        )

        st.write(
            f"**Status:** "
            f"{latest['status']}"
        )

        st.write(
            f"**Entry Time:** "
            f"{latest['entry_time']}"
        )

        st.write(
            f"**Exit Time:** "
            f"{latest['exit_time']}"
        )

        duration = latest[
            "duration_seconds"
        ]

        if pd.notna(
            duration
        ):

            st.write(
                f"**Time Inside Zone:** "
                f"{duration:.1f} seconds"
            )


st.divider()


# ============================================================
# BEHAVIOR ANALYSIS
# ============================================================

st.subheader(
    "🧠 AI Behavior & Situational Awareness"
)

if len(incidents) > 0:

    latest = incidents.iloc[0]

    behavior1, behavior2 = st.columns(
        2
    )

    with behavior1:

        behavior = latest[
            "behavior"
        ]

        if (
            pd.notna(behavior)
            and
            str(behavior).strip()
        ):

            st.warning(
                f"🧠 Behavior: {behavior}"
            )

        else:

            st.info(
                "Behavior analysis pending..."
            )

    with behavior2:

        awareness = latest[
            "situational_awareness"
        ]

        if awareness == "HIGH":

            st.error(
                "🔴 Situational Awareness: HIGH"
            )

        elif awareness == "MEDIUM":

            st.warning(
                "🟠 Situational Awareness: MEDIUM"
            )

        elif awareness == "LOW":

            st.success(
                "🟢 Situational Awareness: LOW"
            )

        else:

            st.info(
                "Situational awareness pending..."
            )

    reason = latest[
        "awareness_reason"
    ]

    if (
        pd.notna(reason)
        and
        str(reason).strip()
    ):

        st.info(
            f"🎯 **Assessment:** {reason}"
        )

else:

    st.info(
        "Behavior analysis will appear "
        "after an intrusion is detected."
    )


st.divider()


# ============================================================
# INCIDENT HISTORY
# ============================================================

st.subheader(
    "📋 Incident History"
)

if len(incidents) > 0:

    display_df = incidents.copy()

    display_df[
        "confidence"
    ] = (
        display_df[
            "confidence"
        ] * 100
    ).round(1).astype(str) + "%"

    display_df[
        "duration_seconds"
    ] = display_df[
        "duration_seconds"
    ].apply(
        lambda x:
        f"{x:.1f} sec"
        if pd.notna(x)
        else "-"
    )

    display_df = display_df.rename(
        columns={

            "intrusion_id":
                "Intrusion ID",

            "object_id":
                "Object ID",

            "event_type":
                "Event",

            "camera_id":
                "Camera",

            "object_type":
                "Object",

            "confidence":
                "Confidence",

            "entry_time":
                "Entry",

            "exit_time":
                "Exit",

            "duration_seconds":
                "Duration",

            "behavior":
                "Behavior",

            "situational_awareness":
                "Awareness",

            "awareness_reason":
                "Assessment",

            "status":
                "Status"
        }
    )

    display_df = display_df[
        [

            "Intrusion ID",

            "Object ID",

            "Event",

            "Camera",

            "Object",

            "Confidence",

            "Entry",

            "Exit",

            "Duration",

            "Behavior",

            "Awareness",

            "Assessment",

            "Status"

        ]
    ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "No incidents recorded yet."
    )


st.divider()


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "BorderVision AI • Smart Border Surveillance Prototype"
)


# ============================================================
# AUTOMATIC REFRESH
# ============================================================

if processing:

    time.sleep(2)

    st.rerun()