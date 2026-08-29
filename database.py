import sqlite3
from datetime import datetime


DATABASE_NAME = "bordervision.db"


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database():

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incidents (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            intrusion_id TEXT,

            event_type TEXT NOT NULL,

            camera_id TEXT NOT NULL,

            object_type TEXT NOT NULL,

            object_id TEXT,

            confidence REAL,

            timestamp TEXT NOT NULL,

            entry_time TEXT,

            exit_time TEXT,

            duration_seconds REAL,

            behavior TEXT,

            situational_awareness TEXT,

            awareness_reason TEXT,

            evidence_path TEXT,

            status TEXT DEFAULT 'NEW'

        )
    """)

    connection.commit()

    connection.close()


# ============================================================
# DATABASE MIGRATION
# ============================================================

def migrate_database():

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()

    cursor.execute(
        "PRAGMA table_info(incidents)"
    )

    existing_columns = {
        row[1]
        for row in cursor.fetchall()
    }


    new_columns = {

        "intrusion_id":
            "TEXT",

        "object_id":
            "TEXT",

        "entry_time":
            "TEXT",

        "exit_time":
            "TEXT",

        "duration_seconds":
            "REAL",

        "behavior":
            "TEXT",

        "situational_awareness":
            "TEXT",

        "awareness_reason":
            "TEXT"
    }


    for column, column_type in new_columns.items():

        if column not in existing_columns:

            cursor.execute(
                f"""
                ALTER TABLE incidents
                ADD COLUMN {column} {column_type}
                """
            )


    connection.commit()

    connection.close()


# ============================================================
# INITIALIZE + MIGRATE
# ============================================================

initialize_database()

migrate_database()


# ============================================================
# CREATE NEW INTRUSION
# ============================================================

def create_intrusion(
    intrusion_id,
    event_type,
    camera_id,
    object_type,
    object_id,
    confidence,
    entry_time,
    evidence_path
):

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()


    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


    cursor.execute("""
        INSERT INTO incidents
        (
            intrusion_id,
            event_type,
            camera_id,
            object_type,
            object_id,
            confidence,
            timestamp,
            entry_time,
            evidence_path,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (

        intrusion_id,

        event_type,

        camera_id,

        object_type,

        object_id,

        confidence,

        timestamp,

        entry_time,

        evidence_path,

        "ACTIVE"

    ))


    connection.commit()

    database_id = cursor.lastrowid

    connection.close()

    return database_id


# ============================================================
# CLOSE / FINALIZE INTRUSION
# ============================================================

def close_intrusion(
    intrusion_id,
    exit_time,
    duration_seconds,
    behavior,
    situational_awareness,
    awareness_reason
):

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()


    cursor.execute("""
        UPDATE incidents

        SET

            exit_time = ?,

            duration_seconds = ?,

            behavior = ?,

            situational_awareness = ?,

            awareness_reason = ?,

            status = ?

        WHERE intrusion_id = ?

    """, (

        exit_time,

        duration_seconds,

        behavior,

        situational_awareness,

        awareness_reason,

        "CLOSED",

        intrusion_id

    ))


    connection.commit()

    connection.close()


# ============================================================
# OLD COMPATIBILITY FUNCTION
# ============================================================

def add_incident(
    event_type,
    camera_id,
    object_type,
    confidence,
    evidence_path
):

    """
    Kept for compatibility with the previous
    BorderVision intrusion detection code.
    """

    connection = sqlite3.connect(
        DATABASE_NAME
    )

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


# ============================================================
# GET INCIDENTS
# ============================================================

def get_incidents():

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()


    cursor.execute("""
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
    """)


    incidents = cursor.fetchall()


    connection.close()

    return incidents


# ============================================================
# CLEAR INCIDENTS
# ============================================================

def clear_incidents():

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()


    cursor.execute(
        "DELETE FROM incidents"
    )


    connection.commit()

    connection.close()

    print(
        "All incident records cleared."
    )