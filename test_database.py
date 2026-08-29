from database import initialize_database, add_incident, get_incidents

# Create database
initialize_database()

# Add test incident
add_incident(
    event_type="INTRUSION",
    camera_id="CAM-01",
    object_type="PERSON",
    confidence=0.65,
    evidence_path="alerts/test.jpg"
)

# Read incidents
incidents = get_incidents()

print()
print("======================================")
print("BORDERVISION INCIDENT DATABASE")
print("======================================")

for incident in incidents:

    print(
        f"ID: {incident[0]} | "
        f"Type: {incident[1]} | "
        f"Camera: {incident[2]} | "
        f"Object: {incident[3]} | "
        f"Confidence: {incident[4]:.2f} | "
        f"Time: {incident[5]} | "
        f"Status: {incident[7]}"
    )

print("======================================")