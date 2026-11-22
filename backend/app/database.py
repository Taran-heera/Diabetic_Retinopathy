from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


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
            CREATE INDEX IF NOT EXISTS idx_screenings_created_at ON screenings(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_simulation_runs_created_at ON simulation_runs(created_at DESC);
            """
        )


def save_screening(path: Path, screening_id: str, file_name: str, result: dict[str, Any]) -> None:
    with connect(path) as connection:
        connection.execute(
            """
            INSERT INTO screenings
            (id, file_name, outcome, confidence, prediction_label, quality_label, result_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                screening_id,
                file_name,
                result["triage"]["outcome"],
                result["prediction"]["confidence"],
                result["prediction"]["label"],
                result["quality"]["label"],
                json.dumps(result),
            ),
        )


def list_screenings(path: Path, limit: int = 50) -> list[dict[str, Any]]:
    with connect(path) as connection:
        rows = connection.execute(
            "SELECT id, file_name, outcome, confidence, prediction_label, quality_label, created_at FROM screenings ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def save_simulation(path: Path, result: dict[str, Any]) -> None:
    with connect(path) as connection:
        connection.execute(
            "INSERT INTO simulation_runs (seed, bottleneck, result_json) VALUES (?, ?, ?)",
            (result["seed"], result["bottleneck"], json.dumps(result)),
        )
