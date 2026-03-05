import psycopg2
from werkzeug.security import generate_password_hash
import re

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

# ======================
# Main Function
# ======================
def create_department_users():
    """
    Connects to the database, fetches all departments, and creates a user account
    for each one with a securely hashed password.
    """
    print("\n" + "="*60)
    print(" C I V I C - C O N N E C T : Department User Seeder".center(60))
    print("="*60)
    
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()

        print("\n[INFO] Fetching departments from the database...")
        cur.execute("SELECT id, name FROM departments ORDER BY name")
        departments = cur.fetchall()

        if not departments:
            print("❌ [ERROR] No departments found. Please run database_setup.py first.")
            return

        print(f"✅ [SUCCESS] Found {len(departments)} departments.")
        print("\n[INFO] Creating user accounts for each department...")
        created_users = []

        for dept_id, dept_name in departments:
            # Create a unique email and password from the department name
            alias = re.sub(r'[^a-z0-9]', '', dept_name.split('/')[0].split('–')[0].split('&')[0].strip().lower().replace(" ", ""))
            
            email = f"{alias}@civic.com"
            password = f"{alias}123"
            full_name = f"{dept_name} Staff"
            
            password_hash = generate_password_hash(password)

            # Insert the new user, avoiding duplicates
            try:
                cur.execute(
                    """
                    INSERT INTO users (full_name, email, password_hash, role, department_id)
                    VALUES (%s, %s, %s, 'department', %s)
                    ON CONFLICT (email) DO NOTHING;
                    """,
                    (full_name, email, password_hash, dept_id)
                )
                conn.commit()
                created_users.append({'email': email, 'password': password, 'name': dept_name})

            except (Exception, psycopg2.Error) as error:
                print(f"❌ [ERROR] Could not insert user for '{dept_name}': {error}")
                conn.rollback()

        print("\n" + "*"*60)
        print("✅ [COMPLETE] Operation successful.".center(60))
        print("The following department user accounts are now available:".center(60))
        print("*"*60)
        
        # Pretty print the results in a table
        print(f"┌{'─'*38}┬{'─'*25}┐")
        print(f"│ {'Email':<36} │ {'Password':<23} │")
        print(f"├{'─'*38}┼{'─'*25}┤")
        for user in created_users:
            print(f"│ {user['email']:<36} │ {user['password']:<23} │")
        print(f"└{'─'*38}┴{'─'*25}┘")
        

    except (Exception, psycopg2.Error) as error:
        print(f"❌ [FATAL ERROR] An unexpected error occurred: {error}")
    finally:
        if conn:
            cur.close()
            conn.close()
            print("\n[INFO] Database connection closed.")

# ======================
# Run the script
# ======================
if __name__ == "__main__":
    create_department_users()

