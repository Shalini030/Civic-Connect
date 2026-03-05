import psycopg2
import pandas as pd
from werkzeug.security import generate_password_hash
import random
import string

# ======================
# Config
# ======================
DB_CONFIG = {
    "dbname": "civic",
    "user": "postgres",
    "password": "Harini@755",
    "host": "localhost",
    "port": 5432,
    "sslmode": "disable"
}

DATASET_PATH = 'municipal_complaint_dataset_cleaned.csv'

# ======================
# Main Function
# ======================
def setup_database():
    """Performs a full reset of the database and seeds it with initial data."""
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()

        print("\n--- WARNING: Performing a FULL database reset. ---")
        cur.execute("DROP TABLE IF EXISTS feedback, complaint_status_history, complaints, users, departments CASCADE;")
        conn.commit()
        print("✅ All old tables dropped.")

        # Recreate tables
        create_tables(cur)
        conn.commit()
        print("✅ All tables recreated.")

        # Seed data
        departments = get_departments_from_csv(DATASET_PATH)
        if departments:
            seed_departments(cur, departments)
            seed_admin_user(cur)
            # ✅ FIX: Seed sample complaints so the admin has data to see
            seed_sample_complaints(cur)
            conn.commit()
            print("✅ All initial data has been seeded.")
        
            print("Resetting database ID sequences...")
            cur.execute("SELECT setval(pg_get_serial_sequence('users', 'id'), coalesce(max(id), 1)) FROM users;")
            cur.execute("SELECT setval(pg_get_serial_sequence('departments', 'id'), coalesce(max(id), 1)) FROM departments;")
            conn.commit()
            print("✅ All ID sequences have been reset.")
        else:
            print("❌ Could not seed departments as the dataset file was not found or was empty.")

    except (Exception, psycopg2.Error) as error:
        print(f"❌ Error while setting up the database: {error}")
    finally:
        if conn:
            cur.close()
            conn.close()
            print("\nDatabase connection closed.")
            print("✅ Database setup is complete.")

# ======================
# Helper Functions
# ======================
def create_tables(cur):
    """Creates all necessary tables in the database."""
    cur.execute("CREATE TABLE departments (id SERIAL PRIMARY KEY, name TEXT NOT NULL UNIQUE);")
    cur.execute("""
        CREATE TABLE users (
            id SERIAL PRIMARY KEY, full_name TEXT NOT NULL, email TEXT UNIQUE, phone TEXT UNIQUE,
            password_hash TEXT NOT NULL, role TEXT CHECK (role IN ('citizen', 'department', 'admin')) NOT NULL,
            department_id INT REFERENCES departments(id), is_active BOOLEAN DEFAULT TRUE, created_at TIMESTAMP DEFAULT now()
        );
    """)
    cur.execute("""
        CREATE TABLE complaints (
            id SERIAL PRIMARY KEY, complaint_ref TEXT UNIQUE NOT NULL, citizen_id INT REFERENCES users(id) ON DELETE CASCADE,
            department_id INT REFERENCES departments(id) ON DELETE SET NULL, description TEXT, image_path TEXT,
            latitude DOUBLE PRECISION NOT NULL, longitude DOUBLE PRECISION NOT NULL,
            status TEXT CHECK (status IN ('new', 'in_progress', 'resolved', 'rejected')) DEFAULT 'new',
            priority TEXT CHECK (priority IN ('Low', 'Medium', 'High')) DEFAULT 'Low',
            created_at TIMESTAMP DEFAULT now(), updated_at TIMESTAMP DEFAULT now()
        );
    """)
    cur.execute("CREATE TABLE complaint_status_history (id SERIAL PRIMARY KEY, complaint_id INT REFERENCES complaints(id) ON DELETE CASCADE, old_status TEXT, new_status TEXT, changed_by INT REFERENCES users(id), changed_at TIMESTAMP DEFAULT now());")
    cur.execute("CREATE TABLE feedback (id SERIAL PRIMARY KEY, complaint_id INT REFERENCES complaints(id) ON DELETE CASCADE, citizen_id INT REFERENCES users(id), rating INT CHECK (rating BETWEEN 1 AND 5), comments TEXT, created_at TIMESTAMP DEFAULT now());")
    
def get_departments_from_csv(filepath):
    """Reads the unique department names from the dataset CSV."""
    try:
        df = pd.read_csv(filepath)
        df.columns = ['description', 'department']
        unique_departments = sorted(list(df['department'].unique()))
        return unique_departments
    except FileNotFoundError:
        print(f"❌ CRITICAL ERROR: The dataset file '{filepath}' was not found.")
        return []

def seed_departments(cur, departments):
    """Seeds the departments table with the required names."""
    print("Seeding new departments from dataset...")
    for dept_name in departments:
        cur.execute("INSERT INTO departments (name) VALUES (%s);", (dept_name,))
    print(f"✅ {len(departments)} Departments seeded.")

def seed_admin_user(cur):
    """Seeds a default admin user with a known password."""
    admin_password = 'admin123'
    hashed_password = generate_password_hash(admin_password)
    cur.execute(
        "INSERT INTO users (full_name, email, password_hash, role) VALUES (%s, %s, %s, %s)",
        ('Admin User', 'admin@civic.com', hashed_password, 'admin')
    )
    print(f"✅ Default admin user created (Email: admin@civic.com, Password: {admin_password}).")

def seed_sample_complaints(cur):
    """Seeds sample complaints to populate the admin dashboard."""
    print("Seeding sample complaints for the admin to view...")
    # Get department IDs
    cur.execute("SELECT id, name FROM departments")
    dept_map = {name: id for id, name in cur.fetchall()}

    # Create a dummy citizen user
    cur.execute(
        "INSERT INTO users (full_name, email, password_hash, role) VALUES (%s, %s, %s, %s) ON CONFLICT (email) DO NOTHING",
        ('Sample Citizen', 'citizen@civic.com', generate_password_hash('citizen123'), 'citizen')
    )
    cur.execute("SELECT id FROM users WHERE email = 'citizen@civic.com'")
    result = cur.fetchone()
    if not result: return # Should not happen, but a safe check
    citizen_id = result[0]

    sample_complaints = [
        ("There is a massive pothole in the middle of the road.", "Engineering – Civil", "Medium"),
        ("Garbage has not been collected from our street for three days.", "Public Health & Solid Waste Management", "Medium"),
        ("The streetlight on my block has been out for a week.", "Engineering – Electrical / Mechanical", "Low"),
        ("A water pipe has burst and is flooding the street near the main market.", "Water Supply & Sewerage", "High")
    ]

    for desc, dept_name, priority in sample_complaints:
        dept_id = dept_map.get(dept_name)
        if dept_id and citizen_id:
            ref = f"CMP-{''.join(random.choices(string.digits, k=8))}"
            lat, lon = 12.9716, 77.5946 # Sample location
            cur.execute(
                """INSERT INTO complaints (complaint_ref, citizen_id, department_id, description, latitude, longitude, priority)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (ref, citizen_id, dept_id, desc, lat, lon, priority)
            )
    print(f"✅ {len(sample_complaints)} Sample complaints seeded.")

# ======================
# Run the script
# ======================
if __name__ == "__main__":
    setup_database()

