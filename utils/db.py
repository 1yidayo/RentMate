import sqlite3
import json
from datetime import datetime
from pathlib import Path
from utils.listing_schema import BOOLEAN_FIELDS, validate_listing

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "rentmate.db"

def init_db():
    """Initialize the SQLite database and create tables."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS listings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            rent INTEGER,
            size_ping REAL,
            location TEXT,
            district TEXT,
            floor TEXT,
            building_type TEXT,
            bedrooms INTEGER,
            bathrooms INTEGER,
            has_ac INTEGER DEFAULT 0,
            has_washing_machine INTEGER DEFAULT 0,
            has_fridge INTEGER DEFAULT 0,
            has_internet INTEGER DEFAULT 0,
            has_parking INTEGER DEFAULT 0,
            pet_friendly INTEGER DEFAULT 0,
            gender_restriction TEXT,
            deposit TEXT,
            utilities TEXT,
            near_mrt TEXT,
            near_school TEXT,
            contact TEXT,
            notes TEXT,
            raw_text TEXT,
            source_url TEXT,
            confidence TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def ensure_db_initialized() -> bool:
    """Initialize only when the database file or listings table is missing.

    Existing databases are checked in read-only mode so normal Streamlit
    reruns do not execute DDL or commit to the database.
    """
    if not DB_PATH.is_file():
        init_db()
        return True

    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'listings'"
        ).fetchone()
    finally:
        conn.close()

    if exists is None:
        init_db()
        return True
    return False

def insert_listing(data: dict) -> int:
    """Insert a new listing and return its ID."""
    data = validate_listing(data)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.now().isoformat()

    cursor.execute("""
        INSERT INTO listings (
            title, rent, size_ping, location, district, floor,
            building_type, bedrooms, bathrooms,
            has_ac, has_washing_machine, has_fridge, has_internet, has_parking,
            pet_friendly, gender_restriction, deposit, utilities,
            near_mrt, near_school, contact, notes,
            raw_text, source_url, confidence, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["title"],
        data.get("rent"),
        data.get("size_ping"),
        data.get("location"),
        data.get("district"),
        data.get("floor"),
        data.get("building_type"),
        data.get("bedrooms"),
        data.get("bathrooms"),
        *(data[field] for field in BOOLEAN_FIELDS),
        data.get("gender_restriction"),
        data.get("deposit"),
        data.get("utilities"),
        data.get("near_mrt"),
        data.get("near_school"),
        data.get("contact"),
        data.get("notes"),
        data.get("raw_text", ""),
        data.get("source_url", ""),
        json.dumps(data["confidence"], ensure_ascii=False) if data["confidence"] is not None else None,
        now,
    ))
    listing_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return listing_id

def get_all_listings() -> list[dict]:
    """Return all listings as a list of dicts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM listings ORDER BY created_at DESC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

def delete_listing(listing_id: int):
    """Delete a listing by ID."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM listings WHERE id = ?", (listing_id,))
    conn.commit()
    conn.close()

def get_listing_by_id(listing_id: int) -> dict | None:
    """Return a single listing by ID."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM listings WHERE id = ?", (listing_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None
