import sqlite3
import os
import sys

# Ensure root directory is on sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import Config

def get_db_connection():
    os.makedirs(os.path.dirname(Config.DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(Config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    conn = get_db_connection()
    schema_path = os.path.join(os.path.dirname(__file__), 'schema.sql')
    with open(schema_path, 'r', encoding='utf-8') as f:
        conn.executescript(f.read())
    
    # Check if products already seeded
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM products")
    count = cursor.fetchone()[0]
    
    if count == 0:
        seed_products = [
            (
                "Falcon Cement",
                "Cement",
                "50 kg bag",
                2500.0,
                "Falcon Cement is premium Ordinary Portland Cement (OPC) known for superior compressive strength and optimal setting time, ideal for all types of residential and commercial structural construction.",
                "OPC 53 Grade equivalent / 50 kg bag",
                "falcon_cement.png"
            ),
            (
                "Lucky Cement",
                "Cement",
                "50 kg bag",
                2300.0,
                "Lucky Cement is Pakistan's leading brand offering exceptional durability, resistance against environmental stressors, and consistent quality for foundations, slabs, and plastering.",
                "Premium Portland / 50 kg bag",
                "lucky_cement.png"
            ),
            (
                "Amreli Steel (60-grade)",
                "Steel",
                "kg",
                285.0,
                "Amreli Steels 60-Grade Deformed Rebars engineered with high yield strength and earthquake resistance, complying with ASTM A615 standards for robust structural reinforcement.",
                "Grade 60 Rebars (ASTM A615) / Sold per kg",
                "amreli_steel.png"
            ),
            (
                "Naveena Steel (60-grade)",
                "Steel",
                "kg",
                280.0,
                "Naveena Steel 60-Grade rebars manufactured using state-of-the-art thermo-mechanically treated (TMT) technology, providing high ductility, tensile strength, and superior weldability.",
                "Grade 60 TMT Rebars / Sold per kg",
                "naveena_steel.png"
            )
        ]
        cursor.executemany("""
            INSERT INTO products (name, category, unit, price, description, grade_or_spec, image_url)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, seed_products)
        conn.commit()
    
    conn.close()

if __name__ == '__main__':
    init_db()
    print("Database initialized successfully!")
