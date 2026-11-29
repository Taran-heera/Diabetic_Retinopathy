"""SQLite persistence: screenings, multi-reader reviews, consensus and audit trail."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}


def initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS screenings (
                id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                outcome TEXT NOT NULL,
                confidence REAL NOT NULL,
                prediction_label TEXT NOT NULL,
                quality_label TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS simulation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                seed INTEGER NOT NULL,
                bottleneck TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS reviewers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Ophthalmologist',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                screening_id TEXT NOT NULL REFERENCES screenings(id) ON DELETE CASCADE,
                reviewer_id TEXT NOT NULL,
                reviewer_name TEXT NOT NULL,
                role TEXT NOT NULL,
                grade INTEGER NOT NULL,
                referable INTEGER NOT NULL,
                agrees_with_ai INTEGER NOT NULL,
                image_gradable INTEGER NOT NULL DEFAULT 1,
                is_adjudication INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(screening_id, reviewer_id, is_adjudication)
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                actor TEXT NOT NULL,
                screening_id TEXT,
                detail TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_screenings_created_at ON screenings(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_simulation_runs_created_at ON simulation_runs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_reviews_screening ON reviews(screening_id);
            CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at DESC);
            """
        )
        existing = _columns(connection, "screenings")
        for column, ddl in {
            "status": "TEXT NOT NULL DEFAULT 'awaiting_review'",
            "required_reads": "INTEGER NOT NULL DEFAULT 1",
            "ai_grade": "INTEGER",
            "final_grade": "INTEGER",
            "priority": "INTEGER NOT NULL DEFAULT 0",
            "patient_ref": "TEXT NOT NULL DEFAULT ''",
            "eye": "TEXT NOT NULL DEFAULT ''",
            "model_name": "TEXT NOT NULL DEFAULT ''",
        }.items():
            if column not in existing:
                connection.execute(f"ALTER TABLE screenings ADD COLUMN {column} {ddl}")


def audit(path: Path, event: str, actor: str, screening_id: str | None = None, detail: dict | None = None) -> None:
    with connect(path) as connection:
        connection.execute(
            "INSERT INTO audit_log (event, actor, screening_id, detail) VALUES (?, ?, ?, ?)",
            (event, actor, screening_id, json.dumps(detail or {})),
        )


def save_screening(path: Path, screening_id: str, file_name: str, result: dict[str, Any], *, required_reads: int,
                   priority: int, patient_ref: str = "", eye: str = "") -> None:
    status = "recapture" if result["triage"]["outcome"] == "RECAPTURE" else "awaiting_review"
    with connect(path) as connection:
        connection.execute(
            """
            INSERT INTO screenings
            (id, file_name, outcome, confidence, prediction_label, quality_label, result_json,
             status, required_reads, ai_grade, priority, patient_ref, eye, model_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (screening_id, file_name, result["triage"]["outcome"], result["prediction"]["confidence"],
             result["prediction"]["label"], result["quality"]["label"], json.dumps(result), status, required_reads,
             result["prediction"]["grade"], priority, patient_ref, eye, result.get("model", {}).get("name", "")),
        )


_SUMMARY = """id, file_name, outcome, confidence, prediction_label, quality_label, created_at, status,
              required_reads, ai_grade, final_grade, priority, patient_ref, eye, model_name,
              (SELECT COUNT(*) FROM reviews r WHERE r.screening_id = screenings.id AND r.is_adjudication = 0) AS reads"""


def list_screenings(path: Path, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
    query = f"SELECT {_SUMMARY} FROM screenings"
    params: list[Any] = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY priority DESC, created_at DESC LIMIT ?"
    params.append(limit)
    with connect(path) as connection:
        return [dict(row) for row in connection.execute(query, params).fetchall()]


def get_screening(path: Path, screening_id: str) -> dict[str, Any] | None:
    with connect(path) as connection:
        row = connection.execute(f"SELECT {_SUMMARY}, result_json FROM screenings WHERE id = ?", (screening_id,)).fetchone()
        if row is None:
            return None
        reviews = connection.execute(
            "SELECT * FROM reviews WHERE screening_id = ? ORDER BY created_at", (screening_id,)).fetchall()
        trail = connection.execute(
            "SELECT event, actor, detail, created_at FROM audit_log WHERE screening_id = ? ORDER BY id", (screening_id,)).fetchall()
    data = dict(row)
    data["result"] = json.loads(data.pop("result_json"))
    data["reviews"] = [dict(r) for r in reviews]
    data["audit"] = [{**dict(a), "detail": json.loads(a["detail"])} for a in trail]
    return data


def add_review(path: Path, screening_id: str, review: dict[str, Any]) -> None:
    with connect(path) as connection:
        connection.execute(
            """
            INSERT INTO reviews (screening_id, reviewer_id, reviewer_name, role, grade, referable, agrees_with_ai,
                                 image_gradable, is_adjudication, notes)
            VALUES (:screening_id, :reviewer_id, :reviewer_name, :role, :grade, :referable, :agrees_with_ai,
                    :image_gradable, :is_adjudication, :notes)
            ON CONFLICT(screening_id, reviewer_id, is_adjudication) DO UPDATE SET
                grade=excluded.grade, referable=excluded.referable, agrees_with_ai=excluded.agrees_with_ai,
                image_gradable=excluded.image_gradable, notes=excluded.notes, created_at=CURRENT_TIMESTAMP
            """,
            {"screening_id": screening_id, **review},
        )


def set_status(path: Path, screening_id: str, status: str, final_grade: int | None) -> None:
    with connect(path) as connection:
        connection.execute("UPDATE screenings SET status = ?, final_grade = ? WHERE id = ?", (status, final_grade, screening_id))


def all_reviews(path: Path) -> list[dict[str, Any]]:
    with connect(path) as connection:
        rows = connection.execute(
            """SELECT r.*, s.ai_grade FROM reviews r JOIN screenings s ON s.id = r.screening_id
               ORDER BY r.created_at""").fetchall()
    return [dict(r) for r in rows]


def upsert_reviewer(path: Path, reviewer_id: str, name: str, role: str) -> None:
    with connect(path) as connection:
        connection.execute(
            "INSERT INTO reviewers (id, name, role) VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, role=excluded.role",
            (reviewer_id, name, role))


def list_reviewers(path: Path) -> list[dict[str, Any]]:
    with connect(path) as connection:
        return [dict(r) for r in connection.execute("SELECT * FROM reviewers ORDER BY name").fetchall()]


def recent_audit(path: Path, limit: int = 100) -> list[dict[str, Any]]:
    with connect(path) as connection:
        rows = connection.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]


def screening_stats(path: Path) -> dict[str, Any]:
    with connect(path) as connection:
        by_status = {r["status"]: r["n"] for r in connection.execute("SELECT status, COUNT(*) n FROM screenings GROUP BY status")}
        by_outcome = {r["outcome"]: r["n"] for r in connection.execute("SELECT outcome, COUNT(*) n FROM screenings GROUP BY outcome")}
        by_grade = {r["ai_grade"]: r["n"] for r in connection.execute(
            "SELECT ai_grade, COUNT(*) n FROM screenings WHERE ai_grade IS NOT NULL GROUP BY ai_grade")}
        per_day = [dict(r) for r in connection.execute(
            """SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n,
                      SUM(CASE WHEN outcome IN ('URGENT_REFERRAL','SPECIALIST_REVIEW') THEN 1 ELSE 0 END) AS flagged
               FROM screenings GROUP BY day ORDER BY day DESC LIMIT 14""")]
        total = connection.execute("SELECT COUNT(*) FROM screenings").fetchone()[0]
        reviews = connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    return {"total": total, "reviews": reviews, "by_status": by_status, "by_outcome": by_outcome,
            "by_grade": {str(k): v for k, v in by_grade.items()}, "per_day": list(reversed(per_day))}


def save_simulation(path: Path, result: dict[str, Any]) -> None:
    with connect(path) as connection:
        connection.execute(
            "INSERT INTO simulation_runs (seed, bottleneck, result_json) VALUES (?, ?, ?)",
            (result["seed"], result["bottleneck"], json.dumps({k: v for k, v in result.items() if k != "timeline"})),
        )
