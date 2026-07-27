# ============================================================
# Smart Classroom Management System - Main Backend (app.py)
# ============================================================
# This is the main server file using Flask (a Python web framework).
# Flask handles URL routes and connects the frontend (HTML pages)
# with the database and machine learning model.

from flask import Flask, render_template, request, jsonify, redirect, url_for
import sqlite3
import os
import json

# Import our custom modules
from ml_model.predictor import train_model, predict_student

# Create Flask app instance
app = Flask(__name__)

# ─────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────

DB_PATH = "classroom.db"  # SQLite database file path

def get_db():
    """Open a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Returns rows as dictionaries
    return conn

def init_db():
    """
    Create all database tables if they don't already exist.
    This runs once when the app starts.
    """
    conn = get_db()
    cursor = conn.cursor()

    # Table: students — stores student basic info
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT NOT NULL,
            roll_no    TEXT UNIQUE NOT NULL,
            class_name TEXT NOT NULL,
            attendance REAL DEFAULT 0,
            marks      REAL DEFAULT 0
        )
    """)

    # Table: timetable — stores weekly schedule entries
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS timetable (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            day        TEXT NOT NULL,
            time_slot  TEXT NOT NULL,
            subject    TEXT NOT NULL,
            teacher    TEXT NOT NULL,
            class_name TEXT NOT NULL
        )
    """)

    # Table: attendance_log — daily attendance records per student
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            date       TEXT NOT NULL,
            status     TEXT NOT NULL,  -- 'Present' or 'Absent'
            FOREIGN KEY(student_id) REFERENCES students(id)
        )
    """)

    # Table: announcements — classroom notices
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS announcements (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            title   TEXT NOT NULL,
            message TEXT NOT NULL,
            date    TEXT NOT NULL
        )
    """)

    # Insert sample announcements if table is empty
    cursor.execute("SELECT COUNT(*) FROM announcements")
    if cursor.fetchone()[0] == 0:
        sample_announcements = [
            ("Mid-Term Exams", "Mid-term exams start from next Monday. All students must carry their ID cards.", "2025-03-10"),
            ("Holiday Notice", "School will remain closed on 15th March for the annual sports day.", "2025-03-08"),
            ("Parent-Teacher Meeting", "PTM is scheduled for 20th March from 10 AM to 1 PM.", "2025-03-05"),
        ]
        cursor.executemany(
            "INSERT INTO announcements (title, message, date) VALUES (?, ?, ?)",
            sample_announcements
        )

    conn.commit()
    conn.close()
    print("✅ Database initialized successfully.")


# ─────────────────────────────────────────
# ROUTE: DASHBOARD (Home Page)
# ─────────────────────────────────────────

@app.route("/")
def dashboard():
    """
    The main dashboard page.
    Shows total students, average attendance, and recent announcements.
    """
    conn = get_db()

    # Count total students
    total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]

    # Calculate average attendance across all students
    avg_row = conn.execute("SELECT AVG(attendance) FROM students").fetchone()[0]
    avg_attendance = round(avg_row, 1) if avg_row else 0

    # Fetch latest 3 announcements
    announcements = conn.execute(
        "SELECT * FROM announcements ORDER BY date DESC LIMIT 3"
    ).fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total_students=total_students,
        avg_attendance=avg_attendance,
        announcements=announcements
    )


# ─────────────────────────────────────────
# ROUTES: STUDENT MANAGEMENT
# ─────────────────────────────────────────

@app.route("/students")
def students():
    """Show all students in a table."""
    conn = get_db()
    all_students = conn.execute("SELECT * FROM students ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("students.html", students=all_students)


@app.route("/students/add", methods=["GET", "POST"])
def add_student():
    """
    GET  → show the Add Student form
    POST → process form data and save to database
    """
    if request.method == "POST":
        # Get form values submitted by the user
        name       = request.form["name"].strip()
        roll_no    = request.form["roll_no"].strip()
        class_name = request.form["class_name"].strip()
        attendance = float(request.form.get("attendance", 0))
        marks      = float(request.form.get("marks", 0))

        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO students (name, roll_no, class_name, attendance, marks) VALUES (?, ?, ?, ?, ?)",
                (name, roll_no, class_name, attendance, marks)
            )
            conn.commit()
            message = "success"
        except sqlite3.IntegrityError:
            # Roll number already exists
            message = "duplicate"
        finally:
            conn.close()

        return redirect(url_for("students") + f"?msg={message}")

    return render_template("add_student.html")


@app.route("/students/edit/<int:student_id>", methods=["GET", "POST"])
def edit_student(student_id):
    """
    GET  → show prefilled edit form for a specific student
    POST → update the student's record in the database
    """
    conn = get_db()

    if request.method == "POST":
        name       = request.form["name"].strip()
        class_name = request.form["class_name"].strip()
        attendance = float(request.form.get("attendance", 0))
        marks      = float(request.form.get("marks", 0))

        conn.execute(
            "UPDATE students SET name=?, class_name=?, attendance=?, marks=? WHERE id=?",
            (name, class_name, attendance, marks, student_id)
        )
        conn.commit()
        conn.close()
        return redirect(url_for("students") + "?msg=updated")

    # Fetch current student data to prefill the form
    student = conn.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
    conn.close()
    return render_template("edit_student.html", student=student)


@app.route("/students/delete/<int:student_id>", methods=["POST"])
def delete_student(student_id):
    """Delete a student record from the database."""
    conn = get_db()
    conn.execute("DELETE FROM students WHERE id=?", (student_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("students") + "?msg=deleted")


# ─────────────────────────────────────────
# ROUTES: TIMETABLE SCHEDULER
# ─────────────────────────────────────────

@app.route("/timetable")
def timetable():
    """
    Show the weekly timetable.
    Groups entries by day for easy display in a grid.
    """
    conn = get_db()
    entries = conn.execute("SELECT * FROM timetable ORDER BY day, time_slot").fetchall()
    conn.close()

    # Organize data: dict like { "Monday": [entry1, entry2], "Tuesday": [...] }
    days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    timetable_data = {day: [] for day in days_order}
    for entry in entries:
        if entry["day"] in timetable_data:
            timetable_data[entry["day"]].append(dict(entry))

    return render_template("timetable.html", timetable=timetable_data, days=days_order)


@app.route("/timetable/add", methods=["POST"])
def add_timetable_entry():
    """
    Add a new timetable slot.
    Checks: same teacher can't have two classes at the same day + time_slot.
    """
    day        = request.form["day"]
    time_slot  = request.form["time_slot"]
    subject    = request.form["subject"]
    teacher    = request.form["teacher"]
    class_name = request.form["class_name"]

    conn = get_db()

    # ── Conflict check ──
    # "Is this teacher already teaching at this day + time_slot?"
    conflict = conn.execute(
        "SELECT * FROM timetable WHERE day=? AND time_slot=? AND teacher=?",
        (day, time_slot, teacher)
    ).fetchone()

    if conflict:
        conn.close()
        return redirect(url_for("timetable") + "?error=conflict")

    conn.execute(
        "INSERT INTO timetable (day, time_slot, subject, teacher, class_name) VALUES (?, ?, ?, ?, ?)",
        (day, time_slot, subject, teacher, class_name)
    )
    conn.commit()
    conn.close()
    return redirect(url_for("timetable") + "?msg=added")


@app.route("/timetable/delete/<int:entry_id>", methods=["POST"])
def delete_timetable_entry(entry_id):
    """Remove a timetable entry."""
    conn = get_db()
    conn.execute("DELETE FROM timetable WHERE id=?", (entry_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("timetable"))


# ─────────────────────────────────────────
# ROUTES: ATTENDANCE
# ─────────────────────────────────────────

@app.route("/attendance")
def attendance():
    """Show all students for marking attendance."""
    conn = get_db()
    all_students = conn.execute("SELECT * FROM students ORDER BY class_name, name").fetchall()
    conn.close()
    return render_template("attendance.html", students=all_students)


@app.route("/attendance/mark", methods=["POST"])
def mark_attendance():
    """
    Receive attendance data submitted from the form.
    Updates the attendance percentage in the students table.
    Also logs the daily attendance in attendance_log.
    """
    import datetime
    today = datetime.date.today().isoformat()

    conn = get_db()
    data = request.form

    for key, value in data.items():
        # Form fields are named like "attendance_5" where 5 is student ID
        if key.startswith("attendance_"):
            student_id = int(key.split("_")[1])
            status = value  # "Present" or "Absent"

            # Log this day's attendance
            conn.execute(
                "INSERT OR IGNORE INTO attendance_log (student_id, date, status) VALUES (?, ?, ?)",
                (student_id, today, status)
            )

    # Recalculate each student's attendance percentage from the log
    students = conn.execute("SELECT id FROM students").fetchall()
    for s in students:
        sid = s["id"]
        total = conn.execute(
            "SELECT COUNT(*) FROM attendance_log WHERE student_id=?", (sid,)
        ).fetchone()[0]
        present = conn.execute(
            "SELECT COUNT(*) FROM attendance_log WHERE student_id=? AND status='Present'", (sid,)
        ).fetchone()[0]
        if total > 0:
            pct = round((present / total) * 100, 1)
            conn.execute("UPDATE students SET attendance=? WHERE id=?", (pct, sid))

    conn.commit()
    conn.close()
    return redirect(url_for("attendance") + "?msg=marked")


# ─────────────────────────────────────────
# ROUTE: ML PREDICTION
# ─────────────────────────────────────────

@app.route("/predict")
def predict_page():
    """Show the ML prediction form and student list."""
    conn = get_db()
    all_students = conn.execute("SELECT * FROM students").fetchall()
    conn.close()
    return render_template("predict.html", students=all_students)


@app.route("/predict/run", methods=["POST"])
def run_prediction():
    """
    Get the student's attendance & marks from the form,
    then run the ML model to predict Pass or Fail.
    """
    attendance = float(request.form["attendance"])
    marks      = float(request.form["marks"])

    # Call our ML predictor (see ml_model/predictor.py)
    result, confidence = predict_student(attendance, marks)

    return jsonify({
        "result":     result,           # "Pass" or "Fail"
        "confidence": f"{confidence}%", # How confident is the model?
        "attendance": attendance,
        "marks":      marks
    })


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

if __name__ == "__main__":
    # Step 1: Set up the database tables
    init_db()

    # Step 2: Train the ML model on startup
    print("🤖 Training ML model...")
    train_model()
    print("✅ ML model ready.")

    # Step 3: Start the Flask development server
    # debug=True means the server auto-restarts when you edit code
    print("🚀 Starting Smart Classroom server at http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
