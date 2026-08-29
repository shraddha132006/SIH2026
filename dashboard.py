import streamlit as st
import sqlite3
import os
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

DATABASE_NAME = "bordervision.db"

st.set_page_config(
    page_title="BorderVision AI",
    page_icon="🛡️",
    layout="wide"
)

# ==========================================
# DATABASE
# ==========================================

def get_incidents():

    connection = sqlite3.connect(DATABASE_NAME)

    query = """
        SELECT
            id,
            event_type,
            camera_id,
            object_type,
            confidence,
            timestamp,
            evidence_path,
            status
        FROM incidents
        ORDER BY id DESC
    """

    df = pd.read_sql_query(query, connection)

    connection.close()

    return df


# ==========================================
# HEADER
# ==========================================

st.title("🛡️ BorderVision AI")
st.caption("Intelligent Border Surveillance & Intrusion Detection")

st.divider()


# ==========================================
# LOAD DATA
# ==========================================

if not os.path.exists(DATABASE_NAME):

    st.error("Incident database not found.")

    st.info(
        "Run the intrusion detection system first."
    )

    st.stop()


incidents = get_incidents()


# ==========================================
# METRICS
# ==========================================

total_incidents = len(incidents)

active_incidents = len(
    incidents[incidents["status"] == "NEW"]
)

cameras = incidents["camera_id"].nunique()

if cameras == 0:
    cameras = 1


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "📹 Cameras",
        cameras
    )

with col2:
    st.metric(
        "🚨 Total Incidents",
        total_incidents
    )

with col3:
    st.metric(
        "⚠️ Active Alerts",
        active_incidents
    )

with col4:
    st.metric(
        "👤 Objects Detected",
        len(incidents)
    )


st.divider()


# ==========================================
# CURRENT STATUS
# ==========================================

st.subheader("System Status")

status_col1, status_col2 = st.columns(2)

with status_col1:

    st.success(
        "🟢 BorderVision AI System Online"
    )

with status_col2:

    st.info(
        "📹 CAM-01 — Surveillance Active"
    )


st.divider()


# ==========================================
# LATEST ALERT
# ==========================================

# ==========================================
# CCTV FEED
# ==========================================

st.subheader("📹 Live Surveillance Feed")

video_path = "videos/test.mp4"

if os.path.exists(video_path):

    st.video(
        video_path,
        autoplay=True,
        loop=True
    )

else:

    st.warning(
        "CCTV video feed unavailable."
    )

st.divider()

st.subheader("🚨 Latest Security Alert")

if len(incidents) > 0:

    latest = incidents.iloc[0]

    alert_col1, alert_col2 = st.columns([1, 2])

    with alert_col1:

        evidence_path = latest["evidence_path"]

    if evidence_path:

        # Get the BorderVision project folder
        project_dir = os.path.dirname(os.path.abspath(__file__))

        # Normalize the database path
        evidence_path = str(evidence_path).replace("\\", "/")

        # Build absolute path
        full_evidence_path = os.path.normpath(
            os.path.join(project_dir, evidence_path)
        )

        st.write(f"Evidence: `{full_evidence_path}`")

        if os.path.isfile(full_evidence_path):

            st.image(
                full_evidence_path,
                caption="Captured Intrusion Evidence",
                use_container_width=True
            )

        else:

            st.error(
                f"Evidence file not found:\n{full_evidence_path}"
            )

    else:

        st.warning("No evidence image recorded.")

    with alert_col2:

        st.error(
            f"🚨 {latest['event_type']}"
        )

        st.write(
            f"**Camera:** {latest['camera_id']}"
        )

        st.write(
            f"**Object:** {latest['object_type']}"
        )

        st.write(
            f"**Confidence:** "
            f"{latest['confidence'] * 100:.1f}%"
        )

        st.write(
            f"**Time:** {latest['timestamp']}"
        )

        st.write(
            f"**Status:** {latest['status']}"
        )

else:

    st.success(
        "No security incidents detected."
    )


st.divider()


# ==========================================
# INCIDENT HISTORY
# ==========================================

st.subheader("📋 Incident History")

if len(incidents) > 0:

    display_df = incidents.copy()

    display_df["confidence"] = (
        display_df["confidence"] * 100
    ).round(1).astype(str) + "%"

    display_df = display_df.rename(
        columns={
            "id": "Incident ID",
            "event_type": "Event",
            "camera_id": "Camera",
            "object_type": "Object",
            "confidence": "Confidence",
            "timestamp": "Time",
            "status": "Status"
        }
    )

    display_df = display_df[
        [
            "Incident ID",
            "Event",
            "Camera",
            "Object",
            "Confidence",
            "Time",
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


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "BorderVision AI • Smart Border Surveillance Prototype"
)