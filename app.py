import json
import os
import sqlite3
import uuid
from datetime import datetime
from functools import wraps
from io import BytesIO
from typing import Dict, Optional, List

from flask import (
    Flask,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash, generate_password_hash

from pipeline import analyze_video


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
DB_PATH = os.path.join(BASE_DIR, "app.db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["RESULT_FOLDER"] = RESULT_DIR
max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "1500"))
app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key")

ALLOWED_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}
DEFAULT_SETTINGS = {
    "SMTP_HOST": "",
    "SMTP_PORT": 587,
    "SMTP_USER": "",
    "SMTP_PASSWORD": "",
    "SMTP_USE_TLS": True,
    "SMTP_USE_SSL": False,
    "NOTIFY_ENABLED": True,
    "NOTIFY_FROM": "",
    "NOTIFY_TO": "",
    "NOTIFY_ON_EVENT": True,
    "NOTIFY_ON_ANY": True,
    "NOTIFY_SUBJECT_PREFIX": "[ADS_Better]",
    "DEBUG_ENABLE_ANGLES": False,
}

DEFAULT_FACULTY_ID = os.getenv("DEFAULT_FACULTY_ID", "faculty")
DEFAULT_FACULTY_PASSWORD = os.getenv("DEFAULT_FACULTY_PASSWORD", "ChangeMe123")


def _utc_now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _format_dt(value: Optional[str]) -> str:
    dt_value = _parse_dt(value)
    if not dt_value:
        return "—"
    return dt_value.strftime("%b %d, %Y %I:%M %p")


def _format_dt_input(value: Optional[str]) -> str:
    dt_value = _parse_dt(value)
    if not dt_value:
        return ""
    return dt_value.strftime("%Y-%m-%dT%H:%M")


def _parse_dt_input(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        dt_value = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt_value.isoformat(timespec="seconds")


def _compute_status_from_times(start_dt: Optional[datetime], end_dt: Optional[datetime]) -> str:
    now = datetime.now()
    if end_dt and now > end_dt:
        return "Completed"
    if start_dt and now < start_dt:
        return "Scheduled"
    return "Active"


def _format_duration(seconds: int) -> str:
    if seconds < 0:
        seconds = 0
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _get_db() -> sqlite3.Connection:
    if "db" not in g:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        g.db = conn
    return g.db


@app.teardown_appcontext
def _close_db(exc: Optional[BaseException]) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def _init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            faculty_id TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS exams (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            course_code TEXT,
            cohort TEXT,
            room TEXT,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Scheduled',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS exam_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_id INTEGER NOT NULL,
            event_time TEXT NOT NULL,
            event_type TEXT NOT NULL,
            details TEXT,
            severity TEXT NOT NULL DEFAULT 'info',
            FOREIGN KEY (exam_id) REFERENCES exams(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_id INTEGER NOT NULL,
            original_filename TEXT NOT NULL,
            stored_filename TEXT NOT NULL,
            annotated_filename TEXT,
            created_at TEXT NOT NULL,
            results_json TEXT,
            FOREIGN KEY (exam_id) REFERENCES exams(id) ON DELETE CASCADE
        )
        """
    )
    conn.commit()

    cur = conn.execute("SELECT COUNT(*) FROM users")
    user_count = cur.fetchone()[0]
    if user_count == 0:
        conn.execute(
            "INSERT INTO users (faculty_id, password_hash, created_at) VALUES (?, ?, ?)",
            (DEFAULT_FACULTY_ID, generate_password_hash(DEFAULT_FACULTY_PASSWORD), _utc_now_iso()),
        )
        conn.commit()
    conn.close()


_init_db()


def _login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def _current_user() -> Optional[sqlite3.Row]:
    user_id = session.get("user_id")
    if not user_id:
        return None
    db = _get_db()
    return db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def _compute_exam_status(exam_row: sqlite3.Row) -> str:
    if exam_row["status"] in {"Completed", "Cancelled"}:
        return exam_row["status"]
    now = datetime.now()
    start_dt = _parse_dt(exam_row["start_time"])
    end_dt = _parse_dt(exam_row["end_time"])
    if start_dt and now < start_dt:
        return "Scheduled"
    if end_dt and now > end_dt:
        return "Completed"
    return "Active"


def _refresh_exam_status(db: sqlite3.Connection, exam_row: sqlite3.Row) -> str:
    new_status = _compute_exam_status(exam_row)
    if new_status != exam_row["status"]:
        db.execute(
            "UPDATE exams SET status = ?, updated_at = ? WHERE id = ?",
            (new_status, _utc_now_iso(), exam_row["id"]),
        )
        db.commit()
    return new_status


def _record_event(
    db: sqlite3.Connection,
    exam_id: int,
    event_type: str,
    details: str,
    severity: str = "info",
) -> None:
    db.execute(
        """
        INSERT INTO exam_events (exam_id, event_time, event_type, details, severity)
        VALUES (?, ?, ?, ?, ?)
        """,
        (exam_id, _utc_now_iso(), event_type, details, severity),
    )
    db.commit()


def _wrap_pdf_text(text: str, width: int = 88) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + (1 if current else 0) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_report(lines: List[str]) -> bytes:
    page_width = 612
    page_height = 792
    margin = 54
    line_height = 14
    lines_per_page = max(1, (page_height - 2 * margin) // line_height)
    pages: List[List[str]] = [
        lines[i : i + lines_per_page] for i in range(0, len(lines), lines_per_page)
    ]
    if not pages:
        pages = [[""]]

    content_objects: List[bytes] = []
    for page_lines in pages:
        content_lines = ["BT", "/F1 12 Tf", f"{margin} {page_height - margin} Td"]
        first = True
        for line in page_lines:
            escaped = _pdf_escape(line)
            if not first:
                content_lines.append(f"0 -{line_height} Td")
            content_lines.append(f"({escaped}) Tj")
            first = False
        content_lines.append("ET")
        content_stream = "\n".join(content_lines).encode("ascii", "ignore")
        content_obj = b"<< /Length " + str(len(content_stream)).encode("ascii") + b" >>\nstream\n"
        content_obj += content_stream + b"\nendstream\n"
        content_objects.append(content_obj)

    object_entries: List[bytes] = []
    object_entries.append(b"<< /Type /Catalog /Pages 2 0 R >>\n")
    page_ids = list(range(3, 3 + len(pages)))
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    object_entries.append(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>\n".encode("ascii")
    )

    content_start = 3 + len(pages)
    font_id = content_start + len(pages)
    for idx, page_id in enumerate(page_ids):
        content_id = content_start + idx
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} {page_height}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>\n"
        )
        object_entries.append(page_obj.encode("ascii"))

    object_entries.extend(content_objects)
    object_entries.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n")

    pdf_parts: List[bytes] = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
    offsets = [0]
    current_offset = len(pdf_parts[0])

    for idx, obj in enumerate(object_entries, start=1):
        offsets.append(current_offset)
        entry = f"{idx} 0 obj\n".encode("ascii") + obj + b"endobj\n"
        pdf_parts.append(entry)
        current_offset += len(entry)

    xref_offset = current_offset
    xref_lines = ["xref", f"0 {len(offsets)}", "0000000000 65535 f "]
    for offset in offsets[1:]:
        xref_lines.append(f"{offset:010d} 00000 n ")
    trailer = (
        "trailer\n"
        f"<< /Size {len(offsets)} /Root 1 0 R >>\n"
        "startxref\n"
        f"{xref_offset}\n"
        "%%EOF\n"
    )
    pdf_parts.append("\n".join(xref_lines).encode("ascii") + b"\n")
    pdf_parts.append(trailer.encode("ascii"))

    return b"".join(pdf_parts)


@app.context_processor
def _inject_globals():
    return {
        "current_user": _current_user(),
        "format_dt": _format_dt,
        "format_dt_input": _format_dt_input,
    }


def _allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _coerce_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _load_settings() -> Dict[str, object]:
    settings = DEFAULT_SETTINGS.copy()
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                settings.update(data)
        except (OSError, json.JSONDecodeError):
            pass

    settings["SMTP_USE_TLS"] = _coerce_bool(settings.get("SMTP_USE_TLS"), True)
    settings["SMTP_USE_SSL"] = _coerce_bool(settings.get("SMTP_USE_SSL"), False)
    settings["NOTIFY_ENABLED"] = _coerce_bool(settings.get("NOTIFY_ENABLED"), True)
    settings["NOTIFY_ON_EVENT"] = _coerce_bool(settings.get("NOTIFY_ON_EVENT"), True)
    settings["NOTIFY_ON_ANY"] = _coerce_bool(settings.get("NOTIFY_ON_ANY"), True)
    settings["DEBUG_ENABLE_ANGLES"] = _coerce_bool(settings.get("DEBUG_ENABLE_ANGLES"), False)

    try:
        settings["SMTP_PORT"] = int(settings.get("SMTP_PORT", 587))
    except (TypeError, ValueError):
        settings["SMTP_PORT"] = 587

    return settings


def _save_settings(settings: Dict[str, object]) -> None:
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2)
    except OSError:
        pass


def _apply_settings_to_env(settings: Dict[str, object]) -> None:
    def _set_env(key: str, value) -> None:
        if value is None or value == "":
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)

    _set_env("SMTP_HOST", settings.get("SMTP_HOST", ""))
    _set_env("SMTP_PORT", settings.get("SMTP_PORT", ""))
    _set_env("SMTP_USER", settings.get("SMTP_USER", ""))
    _set_env("SMTP_PASSWORD", settings.get("SMTP_PASSWORD", ""))
    _set_env("SMTP_USE_TLS", "true" if settings.get("SMTP_USE_TLS") else "false")
    _set_env("SMTP_USE_SSL", "true" if settings.get("SMTP_USE_SSL") else "false")
    _set_env("NOTIFY_ENABLED", "true" if settings.get("NOTIFY_ENABLED") else "false")
    _set_env("NOTIFY_FROM", settings.get("NOTIFY_FROM", ""))
    _set_env("NOTIFY_TO", settings.get("NOTIFY_TO", ""))
    _set_env("NOTIFY_ON_EVENT", "true" if settings.get("NOTIFY_ON_EVENT") else "false")
    _set_env("NOTIFY_ON_ANY", "true" if settings.get("NOTIFY_ON_ANY") else "false")
    _set_env("NOTIFY_SUBJECT_PREFIX", settings.get("NOTIFY_SUBJECT_PREFIX", ""))


@app.route("/")
@_login_required
def index():
    db = _get_db()
    exams_rows = db.execute("SELECT * FROM exams ORDER BY start_time ASC").fetchall()
    exams = []
    now = datetime.now()
    active_exam = None
    next_exam = None
    counts = {"total": 0, "active": 0, "scheduled": 0, "completed": 0}

    for row in exams_rows:
        status = _refresh_exam_status(db, row)
        start_dt = _parse_dt(row["start_time"])
        end_dt = _parse_dt(row["end_time"])
        exam_data = {
            "id": row["id"],
            "title": row["title"],
            "course_code": row["course_code"],
            "cohort": row["cohort"],
            "room": row["room"],
            "start_time": row["start_time"],
            "end_time": row["end_time"],
            "start_label": _format_dt(row["start_time"]),
            "end_label": _format_dt(row["end_time"]),
            "status": status,
        }
        exams.append(exam_data)
        counts["total"] += 1
        if status == "Active":
            counts["active"] += 1
            if active_exam is None:
                active_exam = exam_data
        elif status == "Scheduled":
            counts["scheduled"] += 1
            if start_dt and (next_exam is None or start_dt < next_exam["start_dt"]):
                exam_data["start_dt"] = start_dt
                next_exam = exam_data
        else:
            counts["completed"] += 1

    timer_label = "Time Remaining"
    timer_meta = "No active exam"
    timer_value = "00:00:00"
    if active_exam:
        end_dt = _parse_dt(active_exam["end_time"])
        if end_dt:
            timer_value = _format_duration(int((end_dt - now).total_seconds()))
            timer_meta = f"Ends {active_exam['end_label']}"
    elif next_exam:
        timer_label = "Next Exam"
        timer_value = _format_duration(int((next_exam["start_dt"] - now).total_seconds()))
        timer_meta = f"Starts {next_exam['start_label']}"

    exams_for_upload = [exam for exam in exams if exam["status"] in {"Active", "Scheduled"}]

    recent_events = db.execute(
        """
        SELECT exam_events.*, exams.title AS exam_title
        FROM exam_events
        JOIN exams ON exam_events.exam_id = exams.id
        ORDER BY exam_events.id DESC
        LIMIT 3
        """
    ).fetchall()

    return render_template(
        "index.html",
        active_page="dashboard",
        exams=exams,
        counts=counts,
        active_exam=active_exam,
        next_exam=next_exam,
        timer_label=timer_label,
        timer_value=timer_value,
        timer_meta=timer_meta,
        exams_for_upload=exams_for_upload,
        recent_events=recent_events,
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("index"))

    if request.method == "POST":
        faculty_id = request.form.get("faculty_id", "").strip()
        password = request.form.get("password", "")
        db = _get_db()
        user = db.execute(
            "SELECT * FROM users WHERE faculty_id = ?", (faculty_id,)
        ).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["faculty_id"] = user["faculty_id"]
            flash("Welcome back.", "success")
            return redirect(url_for("index"))
        flash("Invalid faculty ID or password.", "error")

    return render_template(
        "login.html",
        default_faculty_id=DEFAULT_FACULTY_ID,
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/settings", methods=["GET", "POST"])
@_login_required
def settings():
    current = _load_settings()
    if request.method == "POST":
        form_type = request.form.get("form_type", "smtp")
        if form_type == "password":
            user = _current_user()
            if not user:
                flash("Please log in again to change your password.", "error")
                return redirect(url_for("login"))
            current_password = request.form.get("current_password", "")
            new_password = request.form.get("new_password", "")
            confirm_password = request.form.get("confirm_password", "")

            if not check_password_hash(user["password_hash"], current_password):
                flash("Current password is incorrect.", "error")
            elif len(new_password) < 8:
                flash("New password must be at least 8 characters.", "error")
            elif new_password != confirm_password:
                flash("New password and confirmation do not match.", "error")
            else:
                db = _get_db()
                db.execute(
                    "UPDATE users SET password_hash = ? WHERE id = ?",
                    (generate_password_hash(new_password), user["id"]),
                )
                db.commit()
                flash("Password updated successfully.", "success")
        else:
            current["SMTP_HOST"] = request.form.get("SMTP_HOST", "").strip()
            port_raw = request.form.get("SMTP_PORT", "").strip()
            try:
                current["SMTP_PORT"] = int(port_raw) if port_raw else 587
            except ValueError:
                current["SMTP_PORT"] = 587
            current["SMTP_USER"] = request.form.get("SMTP_USER", "").strip()
            current["SMTP_PASSWORD"] = request.form.get("SMTP_PASSWORD", "").strip()
            current["SMTP_USE_TLS"] = request.form.get("SMTP_USE_TLS") == "on"
            current["SMTP_USE_SSL"] = request.form.get("SMTP_USE_SSL") == "on"
            current["NOTIFY_ENABLED"] = request.form.get("NOTIFY_ENABLED") == "on"
            current["NOTIFY_FROM"] = request.form.get("NOTIFY_FROM", "").strip()
            current["NOTIFY_TO"] = request.form.get("NOTIFY_TO", "").strip()
            current["NOTIFY_ON_EVENT"] = request.form.get("NOTIFY_ON_EVENT") == "on"
            current["NOTIFY_ON_ANY"] = request.form.get("NOTIFY_ON_ANY") == "on"
            current["NOTIFY_SUBJECT_PREFIX"] = request.form.get("NOTIFY_SUBJECT_PREFIX", "").strip()
            current["DEBUG_ENABLE_ANGLES"] = request.form.get("DEBUG_ENABLE_ANGLES") == "on"

            _save_settings(current)
            _apply_settings_to_env(current)
            flash("Settings saved.", "success")

    return render_template("settings.html", settings=current, active_page="settings")


@app.route("/exams", methods=["GET", "POST"])
@_login_required
def exams():
    db = _get_db()
    if request.method == "POST":
        form_type = request.form.get("form_type", "create")

        if form_type == "create":
            title = request.form.get("title", "").strip()
            course_code = request.form.get("course_code", "").strip()
            cohort = request.form.get("cohort", "").strip()
            room = request.form.get("room", "").strip()
            start_raw = request.form.get("start_time", "").strip()
            end_raw = request.form.get("end_time", "").strip()
            start_iso = _parse_dt_input(start_raw)
            end_iso = _parse_dt_input(end_raw)
            errors = []

            if not title:
                errors.append("Exam title is required.")
            if not start_iso or not end_iso:
                errors.append("Start and end times are required.")

            start_dt = _parse_dt(start_iso) if start_iso else None
            end_dt = _parse_dt(end_iso) if end_iso else None
            if start_dt and end_dt and end_dt <= start_dt:
                errors.append("End time must be after the start time.")

            if errors:
                for err in errors:
                    flash(err, "error")
                return redirect(url_for("exams"))

            status = _compute_status_from_times(start_dt, end_dt)
            now = _utc_now_iso()
            db.execute(
                """
                INSERT INTO exams (title, course_code, cohort, room, start_time, end_time, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (title, course_code, cohort, room, start_iso, end_iso, status, now, now),
            )
            db.commit()
            exam_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
            _record_event(
                db,
                exam_id,
                "exam_created",
                f"Exam created by {session.get('faculty_id', 'faculty')}",
                "info",
            )
            flash("Exam created successfully.", "success")

        elif form_type == "update":
            exam_id_raw = request.form.get("exam_id", "").strip()
            try:
                exam_id = int(exam_id_raw)
            except ValueError:
                flash("Invalid exam selection.", "error")
                return redirect(url_for("exams"))

            exam_row = db.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
            if not exam_row:
                flash("Exam not found.", "error")
                return redirect(url_for("exams"))

            title = request.form.get("title", "").strip()
            course_code = request.form.get("course_code", "").strip()
            cohort = request.form.get("cohort", "").strip()
            room = request.form.get("room", "").strip()
            start_raw = request.form.get("start_time", "").strip()
            end_raw = request.form.get("end_time", "").strip()
            status_override = request.form.get("status_override", "Auto").strip()

            start_iso = _parse_dt_input(start_raw)
            end_iso = _parse_dt_input(end_raw)
            errors = []
            if not title:
                errors.append("Exam title is required.")
            if not start_iso or not end_iso:
                errors.append("Start and end times are required.")

            start_dt = _parse_dt(start_iso) if start_iso else None
            end_dt = _parse_dt(end_iso) if end_iso else None
            if start_dt and end_dt and end_dt <= start_dt:
                errors.append("End time must be after the start time.")

            if errors:
                for err in errors:
                    flash(err, "error")
                return redirect(url_for("exams"))

            if status_override == "Auto":
                status = _compute_status_from_times(start_dt, end_dt)
            elif status_override in {"Scheduled", "Active", "Completed", "Cancelled"}:
                status = status_override
            else:
                status = exam_row["status"]

            db.execute(
                """
                UPDATE exams
                SET title = ?, course_code = ?, cohort = ?, room = ?,
                    start_time = ?, end_time = ?, status = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title,
                    course_code,
                    cohort,
                    room,
                    start_iso,
                    end_iso,
                    status,
                    _utc_now_iso(),
                    exam_id,
                ),
            )
            db.commit()
            _record_event(
                db,
                exam_id,
                "exam_updated",
                f"Exam updated by {session.get('faculty_id', 'faculty')}",
                "info",
            )
            flash("Exam updated.", "success")

        elif form_type == "delete":
            exam_id_raw = request.form.get("exam_id", "").strip()
            try:
                exam_id = int(exam_id_raw)
            except ValueError:
                flash("Invalid exam selection.", "error")
                return redirect(url_for("exams"))

            exam_row = db.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
            if not exam_row:
                flash("Exam not found.", "error")
                return redirect(url_for("exams"))

            db.execute("DELETE FROM exams WHERE id = ?", (exam_id,))
            db.commit()
            flash("Exam deleted.", "success")

        return redirect(url_for("exams"))

    exam_rows = db.execute("SELECT * FROM exams ORDER BY start_time DESC").fetchall()
    exams_list = []
    for row in exam_rows:
        status = _refresh_exam_status(db, row)
        exam_id = row["id"]
        upload_count = db.execute(
            "SELECT COUNT(*) FROM uploads WHERE exam_id = ?", (exam_id,)
        ).fetchone()[0]
        event_count = db.execute(
            "SELECT COUNT(*) FROM exam_events WHERE exam_id = ?", (exam_id,)
        ).fetchone()[0]
        suspicious_count = db.execute(
            """
            SELECT COUNT(*) FROM exam_events
            WHERE exam_id = ? AND event_type = 'suspicious_event'
            """,
            (exam_id,),
        ).fetchone()[0]

        exams_list.append(
            {
                "id": exam_id,
                "title": row["title"],
                "course_code": row["course_code"],
                "cohort": row["cohort"],
                "room": row["room"],
                "start_time": row["start_time"],
                "end_time": row["end_time"],
                "start_label": _format_dt(row["start_time"]),
                "end_label": _format_dt(row["end_time"]),
                "start_input": _format_dt_input(row["start_time"]),
                "end_input": _format_dt_input(row["end_time"]),
                "status": status,
                "upload_count": upload_count,
                "event_count": event_count,
                "suspicious_count": suspicious_count,
            }
        )

    return render_template("exams.html", exams=exams_list, active_page="exams")


@app.route("/history")
@_login_required
def history():
    db = _get_db()
    exam_rows = db.execute("SELECT * FROM exams ORDER BY end_time DESC").fetchall()
    history_exams = []
    for row in exam_rows:
        status = _refresh_exam_status(db, row)
        if status not in {"Completed", "Cancelled"}:
            continue
        exam_id = row["id"]
        upload_count = db.execute(
            "SELECT COUNT(*) FROM uploads WHERE exam_id = ?", (exam_id,)
        ).fetchone()[0]
        suspicious_count = db.execute(
            """
            SELECT COUNT(*) FROM exam_events
            WHERE exam_id = ? AND event_type = 'suspicious_event'
            """,
            (exam_id,),
        ).fetchone()[0]
        history_exams.append(
            {
                "id": exam_id,
                "title": row["title"],
                "course_code": row["course_code"],
                "cohort": row["cohort"],
                "room": row["room"],
                "start_label": _format_dt(row["start_time"]),
                "end_label": _format_dt(row["end_time"]),
                "status": status,
                "upload_count": upload_count,
                "suspicious_count": suspicious_count,
            }
        )

    events = db.execute(
        """
        SELECT exam_events.*, exams.title AS exam_title
        FROM exam_events
        JOIN exams ON exam_events.exam_id = exams.id
        ORDER BY exam_events.event_time DESC
        LIMIT 80
        """
    ).fetchall()

    return render_template(
        "history.html", exams=history_exams, events=events, active_page="history"
    )


@app.route("/exams/<int:exam_id>/report")
@_login_required
def exam_report(exam_id: int):
    db = _get_db()
    exam_row = db.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
    if not exam_row:
        abort(404)

    status = _refresh_exam_status(db, exam_row)
    uploads = db.execute(
        "SELECT * FROM uploads WHERE exam_id = ? ORDER BY created_at ASC", (exam_id,)
    ).fetchall()
    events = db.execute(
        "SELECT * FROM exam_events WHERE exam_id = ? ORDER BY event_time ASC", (exam_id,)
    ).fetchall()

    lines: List[str] = []
    lines.append("Exam Integrity Report")
    lines.append("")
    lines.append(f"Title: {exam_row['title']}")
    lines.append(f"Course Code: {exam_row['course_code'] or '-'}")
    lines.append(f"Cohort: {exam_row['cohort'] or '-'}")
    lines.append(f"Room: {exam_row['room'] or '-'}")
    lines.append(f"Start: {_format_dt(exam_row['start_time'])}")
    lines.append(f"End: {_format_dt(exam_row['end_time'])}")
    lines.append(f"Status: {status}")
    lines.append(f"Generated: {_format_dt(_utc_now_iso())}")
    lines.append("")
    lines.append("Uploads")
    if uploads:
        for upload in uploads:
            entry = (
                f"- {upload['original_filename']} | "
                f"{_format_dt(upload['created_at'])} | "
                f"stored: {upload['stored_filename']}"
            )
            for wrapped in _wrap_pdf_text(entry):
                lines.append(wrapped)
    else:
        lines.append("No uploads recorded.")
    lines.append("")
    lines.append("Events")
    if events:
        for event in events:
            entry = (
                f"- {_format_dt(event['event_time'])} | "
                f"{event['event_type']} | {event['severity']} | {event['details'] or ''}"
            )
            for wrapped in _wrap_pdf_text(entry):
                lines.append(wrapped)
    else:
        lines.append("No events recorded.")

    pdf_bytes = _build_pdf_report(lines)
    safe_title = secure_filename(exam_row["title"]) or f"exam_{exam_id}"
    filename = f"{safe_title}_report.pdf"
    return send_file(
        BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


@app.route("/upload", methods=["POST"])
@_login_required
def upload():
    settings = _load_settings()
    _apply_settings_to_env(settings)
    debug_enable_angles = bool(settings.get("DEBUG_ENABLE_ANGLES"))

    exam_id_raw = request.form.get("exam_id", "").strip()
    try:
        exam_id = int(exam_id_raw)
    except ValueError:
        return render_template(
            "result.html",
            error="Select a valid exam before uploading.",
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )

    db = _get_db()
    exam_row = db.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
    if not exam_row:
        return render_template(
            "result.html",
            error="Selected exam was not found.",
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )

    if "video" not in request.files:
        return render_template(
            "result.html",
            error="No video file provided.",
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )

    file = request.files["video"]
    if file.filename == "":
        return render_template(
            "result.html",
            error="No selected file.",
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )

    filename = secure_filename(file.filename)
    if not filename:
        return render_template(
            "result.html",
            error="Invalid filename.",
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )
    if not _allowed_file(filename):
        return render_template(
            "result.html",
            error="Unsupported file type.",
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )

    unique_prefix = uuid.uuid4().hex[:8]
    upload_name = f"{unique_prefix}_{filename}"
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], upload_name)
    file.save(upload_path)

    base_name, _ = os.path.splitext(upload_name)
    out_filename = f"{base_name}_annotated_{uuid.uuid4().hex[:8]}.mp4"
    output_path = os.path.join(app.config["RESULT_FOLDER"], out_filename)

    try:
        results: Dict[str, object] = analyze_video(
            video_path=upload_path,
            output_path=output_path,
            models_dir=MODELS_DIR,
            detection_interval=_env_int("DETECTION_INTERVAL", 5),
            window_size=_env_int("WINDOW_SIZE", 30),
            gaze_threshold_deg=_env_float("GAZE_THRESHOLD_DEG", 20.0),
            max_disappeared=_env_int("MAX_DISAPPEARED", 30),
            event_cooldown_frames=_env_int("EVENT_COOLDOWN_FRAMES", 30),
            bbox_padding=_env_float("BBOX_PADDING", 0.08),
        )
    except Exception as exc:
        return render_template(
            "result.html",
            error=f"Processing failed: {exc}",
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )

    if not results.get("all_models_used"):
        return render_template(
            "result.html",
            error=(
                "Results hidden because all three models were not used in this run. "
                "Ensure `best_pose.pt` and `best_cheat.pt` are present, and that at least one "
                "student is classified as suspicious/cheating so stage-2 YOLO runs."
            ),
            debug_enable_angles=debug_enable_angles,
            active_page="dashboard",
        )

    results_json = json.dumps(results, default=str)
    db.execute(
        """
        INSERT INTO uploads (exam_id, original_filename, stored_filename, annotated_filename, created_at, results_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (exam_id, filename, upload_name, out_filename, _utc_now_iso(), results_json),
    )
    db.commit()

    suspicious_events = results.get("suspicious_events", []) or []
    if suspicious_events:
        event_rows = []
        for event in suspicious_events:
            student_id = event.get("student_id", "Unknown")
            behavior = event.get("behavior", "Unspecified")
            objects = ", ".join(event.get("objects", []) or [])
            timestamp = event.get("timestamp")
            details = f"Student {student_id} | {behavior}"
            if objects:
                details += f" | Objects: {objects}"
            if timestamp is not None:
                details += f" | t={timestamp:.2f}s"
            event_rows.append(
                (exam_id, _utc_now_iso(), "suspicious_event", details, "warning")
            )
        db.executemany(
            """
            INSERT INTO exam_events (exam_id, event_time, event_type, details, severity)
            VALUES (?, ?, ?, ?, ?)
            """,
            event_rows,
        )
        db.commit()

    _record_event(
        db,
        exam_id,
        "analysis_run",
        f"Processed {filename} | Suspicious events: {len(suspicious_events)}",
        "info",
    )

    return render_template(
        "result.html",
        results=results,
        output_video=out_filename,
        debug_enable_angles=debug_enable_angles,
        active_page="dashboard",
        exam_id=exam_id,
    )


@app.route("/results/<path:filename>")
@_login_required
def download_result(filename):
    return send_from_directory(app.config["RESULT_FOLDER"], filename, as_attachment=True)


@app.route("/results/preview/<path:filename>")
@_login_required
def preview_result(filename):
    return send_from_directory(app.config["RESULT_FOLDER"], filename, as_attachment=False)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
