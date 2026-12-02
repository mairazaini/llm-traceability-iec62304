"""pipeline/db_store.py — SQLite audit log. Feeds the confidence calibration table."""
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = "output/traceability.db"


def init_db():
    Path("output").mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trace_links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT, run_number INTEGER, timestamp TEXT,
            req_id TEXT, risk_class TEXT, test_name TEXT,
            pass1_score INTEGER, pass2_verdict TEXT, pass2_confidence INTEGER,
            pass2_rationale TEXT, coverage_type TEXT, ground_truth INTEGER
        )
    """)
    conn.commit()
    conn.close()


def insert_link(run_id, run_number, req_id, risk_class, test_name,
                pass1_score, verdict, confidence, rationale, coverage_type, ground_truth):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO trace_links
        (run_id, run_number, timestamp, req_id, risk_class, test_name,
         pass1_score, pass2_verdict, pass2_confidence, pass2_rationale,
         coverage_type, ground_truth)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (run_id, run_number, datetime.utcnow().isoformat(),
          req_id, risk_class, test_name, pass1_score, verdict, confidence,
          rationale, coverage_type, 1 if ground_truth else 0))
    conn.commit()
    conn.close()
