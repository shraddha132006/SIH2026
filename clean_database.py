import sqlite3

connection = sqlite3.connect("bordervision.db")
cursor = connection.cursor()

cursor.execute("""
    DELETE FROM incidents
    WHERE evidence_path = 'alerts/test.jpg'
""")

connection.commit()

print(f"Removed {cursor.rowcount} test incident(s).")

connection.close()