import sqlite3
from datetime import datetime

DATABASE_NAME = "bordervision.db"


def initialize_database():

    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incidents (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            event_type TEXT NOT NULL,

            camera_id TEXT NOT NULL,

            object_type TEXT NOT NULL,

            confidence REAL,

            timestamp TEXT NOT NULL,

            evidence_path TEXT,

            status TEXT DEFAULT 'NEW'

        )
    """)

    connection.commit()
    connection.close()


def add_incident(
    event_type,
    camera_id,
    object_type,
    confidence,
    evidence_path
):

    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    cursor.execute("""
        INSERT INTO incidents
        (
            event_type,
            camera_id,
            object_type,
            confidence,
            timestamp,
            evidence_path,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        event_type,
        camera_id,
        object_type,
        confidence,
        timestamp,
        evidence_path,
        "NEW"
    ))

    connection.commit()
    connection.close()


def get_incidents():

    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute("""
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
    """)

    incidents = cursor.fetchall()

    connection.close()

    return incidents

def clear_incidents():
    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()

    cursor.execute("DELETE FROM incidents")

    conn.commit()
    conn.close()

    print("All incident records cleared.")