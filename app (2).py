from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import psycopg2
import psycopg2.extras
import random
import string
import pickle
import joblib
import os
import uuid
from difflib import SequenceMatcher
import datetime # ✅ Added for date handling in analytics

# ======================
# Config
# ======================
app = Flask(__name__)
CORS(app)

DB_CONFIG = {
    "dbname": "civic",
    "user": "postgres",
    "password": "Harini@755",
    "host": "localhost",
    "port": 5432,
    "sslmode": "disable"
}

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DUPLICATE_DISTANCE_THRESHOLD = 0.0005 
DUPLICATE_SIMILARITY_THRESHOLD = 0.7

model = None
departments_map = {}
MODEL_ENABLED = False

def load_model_and_map():
    global model, departments_map, MODEL_ENABLED
    try:
        with open('complaint_classifier.pkl', 'rb') as f:
            model = joblib.load(f)
        with open('departments_map.pkl', 'rb') as f:
            departments_map = pickle.load(f)
        print("✅ Machine learning model and department map stub loaded successfully.")
        MODEL_ENABLED = True
    except Exception as e:
        print(f"❌ CRITICAL ERROR during model loading: {e}")
        MODEL_ENABLED = False

def populate_department_map_from_db():
    if not MODEL_ENABLED: return
    conn = get_db()
    if not conn: return
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, name FROM departments")
        db_departments = cur.fetchall()
        live_db_map = {row['name']: row['id'] for row in db_departments}
        
        for dept_name in departments_map:
            matching_db_key = next((db_name for db_name in live_db_map if dept_name in db_name), None)
            if matching_db_key:
                departments_map[dept_name] = live_db_map[matching_db_key]

        print("✅ Department map successfully populated with database IDs.")
    except Exception as e:
        print(f"❌ CRITICAL ERROR while populating department map: {e}")
    finally:
        if conn: conn.close()


def get_db():
    try:
        return psycopg2.connect(**DB_CONFIG, cursor_factory=psycopg2.extras.RealDictCursor)
    except psycopg2.OperationalError as e:
        print(f"Database connection error: {e}")
        return None

# ======================
# Helper Functions
# ======================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def assign_priority(description):
    desc_lower = description.lower()
    if any(k in desc_lower for k in ["fire", "accident", "emergency", "collapse", "power", "electric"]): return "High"
    if any(k in desc_lower for k in ["leak", "blockage", "outage", "broken", "sewage"]): return "Medium"
    return "Low"

def find_duplicate_complaint(conn, description, latitude, longitude):
    cur = conn.cursor()
    cur.execute("""
        SELECT complaint_ref, description FROM complaints WHERE status IN ('new', 'in_progress')
        AND latitude BETWEEN %s AND %s AND longitude BETWEEN %s AND %s
    """, (latitude - DUPLICATE_DISTANCE_THRESHOLD, latitude + DUPLICATE_DISTANCE_THRESHOLD,
          longitude - DUPLICATE_DISTANCE_THRESHOLD, longitude + DUPLICATE_DISTANCE_THRESHOLD))
    potential_duplicates = cur.fetchall()
    cur.close()
    for complaint in potential_duplicates:
        if SequenceMatcher(None, description, complaint['description']).ratio() >= DUPLICATE_SIMILARITY_THRESHOLD:
            return complaint['complaint_ref']
    return None

# ======================
# Auth & Pages
# ======================
@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/login-register")
def login_register_page():
    return render_template("index.html")

@app.route("/register", methods=["POST"])
def register():
    data = request.json
    full_name, email, phone, password = data.get("full_name"), data.get("email"), data.get("phone"), data.get("password")
    if not all([full_name, email, password]): return jsonify({"error": "Missing required fields"}), 400
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    try:
        cur = conn.cursor()
        cur.execute("SELECT id FROM users WHERE email = %s", (email,))
        if cur.fetchone(): return jsonify({"error": "An account with this email already exists."}), 409
        if phone:
            cur.execute("SELECT id FROM users WHERE phone = %s", (phone,))
            if cur.fetchone(): return jsonify({"error": "An account with this phone number already exists."}), 409
            
        cur.execute(
            "INSERT INTO users (full_name, email, phone, password_hash, role) VALUES (%s, %s, %s, %s, 'citizen') RETURNING id",
            (full_name, email, phone, generate_password_hash(password))
        )
        user_id = cur.fetchone()["id"]
        conn.commit()
        return jsonify({"message": "Registered successfully", "user_id": user_id}), 201
    except Exception as e:
        conn.rollback()
        return jsonify({"error": f"Database Error: {str(e).splitlines()[0]}"}), 500
    finally:
        if conn: conn.close()

@app.route("/login", methods=["POST"])
def login():
    data = request.json
    email = data.get("email")
    password = data.get("password")
    
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE email = %s AND is_active = TRUE", (email,))
    user = cur.fetchone()
    cur.close()
    conn.close()
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid credentials"}), 401
    
    user_data = {"id": user["id"], "role": user["role"], "name": user["full_name"]}
    if user["role"] == "department":
        user_data["department_id"] = user["department_id"]
        
    return jsonify({"message": "Login successful", "user": user_data})

@app.route("/forgot-password", methods=["POST"])
def forgot_password():
    email = request.json.get("email")
    if not email: return jsonify({"error": "Email is required"}), 400
    
    temp_password = ''.join(random.choices(string.ascii_letters + string.digits, k=10))
    hashed_pw = generate_password_hash(temp_password)
    
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    
    cur = conn.cursor()
    cur.execute("UPDATE users SET password_hash = %s WHERE email = %s RETURNING id", (hashed_pw, email))
    result = cur.fetchone()
    conn.commit()
    cur.close()
    conn.close()
    
    if result:
        return jsonify({"message": "Temporary password generated", "temp_password": temp_password})
    else:
        return jsonify({"error": "Email not found in our records"}), 404


@app.route("/departments", methods=["GET"])
def list_departments():
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    cur.execute("SELECT id, name FROM departments ORDER BY name")
    departments = cur.fetchall()
    cur.close()
    conn.close()
    return jsonify(departments)

# ======================
# ✅ NEW ROUTE TO SERVE UPLOADED IMAGES
# ======================
@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# ======================
# Analytics API Routes
# ======================
@app.route("/api/analytics/summary", methods=["GET"])
def get_analytics_summary():
    """Provides a count of complaints for each status."""
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    
    cur.execute("SELECT status, COUNT(id) as count FROM complaints GROUP BY status;")
    data = cur.fetchall()
    cur.close()
    conn.close()
    
    summary = {'new': 0, 'in_progress': 0, 'resolved': 0, 'rejected': 0}
    for row in data:
        if row['status']:
            summary[row['status']] = row['count']
            
    return jsonify(summary)

@app.route("/api/analytics/trends", methods=["GET"])
def get_analytics_trends():
    """Provides the count of new complaints per day for the last 30 days."""
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    
    cur.execute("""
        SELECT 
            created_at::date as complaint_date,
            COUNT(id) as count
        FROM complaints
        WHERE created_at >= NOW() - INTERVAL '30 days'
        GROUP BY complaint_date
        ORDER BY complaint_date;
    """)
    data = cur.fetchall()
    cur.close()
    conn.close()

    for row in data:
        if isinstance(row['complaint_date'], datetime.date):
            row['complaint_date'] = row['complaint_date'].isoformat()
            
    return jsonify(data)

@app.route("/api/analytics/department-statuses", methods=["GET"])
def get_analytics_department_statuses():
    """Provides counts of new, in_progress, and resolved complaints for each department."""
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    
    cur.execute("""
        SELECT 
            d.name as department_name,
            c.status,
            COUNT(c.id) as count
        FROM departments d
        LEFT JOIN complaints c ON d.id = c.department_id AND c.status IN ('new', 'in_progress', 'resolved')
        GROUP BY d.name, c.status
        ORDER BY d.name;
    """)
    data = cur.fetchall()
    cur.close()
    conn.close()
    
    department_stats = {}
    for row in data:
        dept_name = row['department_name']
        if dept_name not in department_stats:
            department_stats[dept_name] = {'new': 0, 'in_progress': 0, 'resolved': 0}
        
        if row['status']:
            department_stats[dept_name][row['status']] = row['count']
            
    return jsonify(department_stats)

# ======================
# Citizen Routes
# ======================
@app.route("/complaints", methods=["POST"])
def file_complaint():
    citizen_id, description = request.form.get("citizen_id"), request.form.get("description")
    latitude, longitude = request.form.get("latitude", type=float), request.form.get("longitude", type=float)
    if not all([citizen_id, description, latitude, longitude]): return jsonify({"error": "Missing required fields."}), 400
    
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    duplicate_ref = find_duplicate_complaint(conn, description, latitude, longitude)
    if duplicate_ref:
        return jsonify({"error": f"This may be a duplicate of an existing complaint: {duplicate_ref}."}), 409

    department_id_str = request.form.get("department_id")
    department_id = int(department_id_str) if department_id_str else None

    if not department_id:
        if not MODEL_ENABLED: return jsonify({"error": "Auto-classification unavailable. Please select a department."}), 400
        predicted_dept_name = model.predict([description])[0]
        department_id = departments_map.get(predicted_dept_name)
        if not department_id: return jsonify({"error": "Could not auto-classify. Please select a department."}), 400
    
    image_filename = None
    if 'image' in request.files:
        file = request.files['image']
        if file and allowed_file(file.filename):
            unique_filename = str(uuid.uuid4()) + os.path.splitext(secure_filename(file.filename))[1]
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], unique_filename))
            image_filename = unique_filename

    try:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO complaints (complaint_ref, citizen_id, department_id, description, latitude, longitude, priority, image_path)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (f"CMP-{''.join(random.choices(string.digits, k=8))}", citizen_id, department_id, description, latitude, longitude, assign_priority(description), image_filename)
        )
        complaint_id = cur.fetchone()["id"]
        conn.commit()
        return jsonify({"message": "Complaint filed", "complaint_id": complaint_id}), 201
    except Exception as e:
        conn.rollback()
        return jsonify({"error": "Could not file complaint due to a database error."}), 500
    finally:
        if conn: conn.close()

@app.route("/complaints/<int:citizen_id>", methods=["GET"])
def my_complaints(citizen_id):
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    cur.execute("""
        SELECT c.*, d.name as department_name FROM complaints c
        LEFT JOIN departments d ON c.department_id = d.id
        WHERE c.citizen_id = %s ORDER BY c.created_at DESC
    """, (citizen_id,))
    complaints = cur.fetchall()
    cur.close()
    conn.close()
    return jsonify(complaints)

# ================================
# Admin & Department Routes
# ================================
@app.route("/department/complaints/<int:department_id>", methods=["GET"])
def get_department_complaints(department_id):
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    # ✅ MODIFIED QUERY
    cur.execute("""
        SELECT c.*, u.full_name as citizen_name
        FROM complaints c
        JOIN users u ON c.citizen_id = u.id
        WHERE c.department_id = %s
        ORDER BY c.status, c.priority DESC, c.created_at ASC
    """, (department_id,))
    complaints = cur.fetchall()
    cur.close()
    conn.close()
    return jsonify(complaints)

@app.route("/admin/complaints", methods=["GET"])
def get_all_complaints():
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    cur = conn.cursor()
    # ✅ MODIFIED QUERY
    cur.execute("""
        SELECT c.*, d.name as department_name, u.full_name as citizen_name
        FROM complaints c
        LEFT JOIN departments d ON c.department_id = d.id
        JOIN users u ON c.citizen_id = u.id
        ORDER BY c.created_at DESC
    """)
    complaints = cur.fetchall()
    cur.close()
    conn.close()
    return jsonify(complaints)

@app.route("/complaints/<int:complaint_id>/status", methods=["POST"])
def update_complaint_status(complaint_id):
    data = request.json
    new_status = data.get("new_status")
    user_id = data.get("user_id")

    if not all([new_status, user_id]):
        return jsonify({"error": "Missing new status or user ID"}), 400
    
    conn = get_db()
    if not conn: return jsonify({"error": "Database connection failed."}), 500
    
    try:
        cur = conn.cursor()
        cur.execute("SELECT status FROM complaints WHERE id = %s", (complaint_id,))
        result = cur.fetchone()
        if not result:
            return jsonify({"error": "Complaint not found"}), 404
        old_status = result['status']

        cur.execute(
            "UPDATE complaints SET status = %s, updated_at = now() WHERE id = %s",
            (new_status, complaint_id)
        )
        cur.execute(
            "INSERT INTO complaint_status_history (complaint_id, old_status, new_status, changed_by) VALUES (%s, %s, %s, %s)",
            (complaint_id, old_status, new_status, user_id)
        )
        
        conn.commit()
        return jsonify({"message": "Status updated successfully"}), 200
    except Exception as e:
        conn.rollback()
        return jsonify({"error": f"Database error: {e}"}), 500
    finally:
        if conn: conn.close()

# ======================
# Run
# ======================
if __name__ == "__main__":
    load_model_and_map()
    populate_department_map_from_db()
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host='0.0.0.0', port=port)