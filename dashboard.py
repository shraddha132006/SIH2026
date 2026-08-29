import streamlit as st
import sqlite3
import os
import pandas as pd
import subprocess
import sys
import time


# ============================================================
# CONFIGURATION
# ============================================================

DATABASE_NAME = "bordervision.db"

PROJECT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESS_SCRIPT = os.path.join(
    PROJECT_DIR,
    "process_video.py"
)

PROCESSED_DIR = os.path.join(
    PROJECT_DIR,
    "processed"
)

LIVE_FRAME_PATH = os.path.join(
    PROCESSED_DIR,
    "live_frame.jpg"
)

FINAL_VIDEO_PATH = os.path.join(
    PROCESSED_DIR,
    "surveillance_output.mp4"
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
# SESSION STATE
# ============================================================

if "process" not in st.session_state:
    st.session_state.process = None

if "surveillance_started" not in st.session_state:
    st.session_state.surveillance_started = False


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
# START PROCESSOR
# ============================================================

def start_processor():

    # --------------------------------------------------------
    # Check processor
    # --------------------------------------------------------

    if not os.path.exists(
        PROCESS_SCRIPT
    ):

        st.error(
            "process_video.py not found."
        )

        return


    # --------------------------------------------------------
    # Make processed directory
    # --------------------------------------------------------

    os.makedirs(
        PROCESSED_DIR,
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
    # Start AI processor
    # --------------------------------------------------------

    try:

        process = subprocess.Popen(
            [
                sys.executable,
                PROCESS_SCRIPT
            ],
            cwd=PROJECT_DIR
        )

        st.session_state.process = process

        st.session_state.surveillance_started = True

    except Exception as e:

        st.error(
            f"Could not start AI processor: {e}"
        )


# ============================================================
# STOP PROCESSOR
# ============================================================

def stop_processor():

    process = st.session_state.process

    if process is not None:

        try:

            process.terminate()

        except Exception:
            pass


    st.session_state.process = None

    st.session_state.surveillance_started = False


# ============================================================
# PROCESS STATUS
# ============================================================

process = st.session_state.process

processing = False


if process is not None:

    if process.poll() is None:

        processing = True

    else:

        processing = False

        st.session_state.process = None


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

            # Clear previous database records
            clear_incidents()

            # Start processor
            start_processor()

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

    st.info(
        "📹 CAM-01 — CCTV Surveillance"
    )


with status3:

    incidents_status = get_incidents()

    if len(incidents_status) > 0:

        latest_status = incidents_status.iloc[0]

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

    # --------------------------------------------------------
    # LIVE AI FRAME
    # --------------------------------------------------------

    if os.path.exists(
        LIVE_FRAME_PATH
    ):

        st.image(
            LIVE_FRAME_PATH,
            caption="CAM-01 — Live AI Processing",
            use_container_width=True
        )

        st.info(
            "🤖 AI is processing the CCTV footage..."
        )

    else:

        st.info(
            "⏳ Starting AI camera processing..."
        )


elif os.path.exists(
    FINAL_VIDEO_PATH
):

    # --------------------------------------------------------
    # FINAL PROCESSED VIDEO
    # --------------------------------------------------------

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
        "📹 Press START SURVEILLANCE to begin."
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


    # ========================================================
    # ALERT STATE
    # ========================================================

    if latest["status"] == "ACTIVE":

        st.error(
            "🚨 INTRUSION DETECTED — SECURITY ALERT ACTIVE"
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

                st.image(
                    full_evidence_path,
                    caption="📸 Intrusion Evidence",
                    use_container_width=True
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


    # Confidence

    display_df[
        "confidence"
    ] = (
        display_df[
            "confidence"
        ] * 100
    ).round(1).astype(str) + "%"


    # Duration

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

    time.sleep(1)

    st.rerun()