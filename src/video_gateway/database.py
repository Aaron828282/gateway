from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .security import GeneratedCredential, generate_credential, generate_team_id, hash_secret


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class TeamRecord:
    team_id: str
    team_name: str
    tenant_scope: str
    status: str
    expires_at: str | None
    client_id: str
    client_secret_hash: str
    secret_version: int
    allow_frame_vision: bool
    allow_script_analysis: bool
    allow_rewrite_script: bool
    allow_first_frame_image: bool
    allow_video_generate: bool
    allow_debug: bool
    max_requests_per_day: int
    max_requests_per_minute: int
    max_video_duration_seconds: int
    max_frame_count: int
    allowed_prompt_labels: list[str]
    allowed_models: list[str]


def connect_db(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(database_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(database_path: Path) -> None:
    with connect_db(database_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS teams (
                team_id TEXT PRIMARY KEY,
                team_name TEXT NOT NULL,
                tenant_scope TEXT NOT NULL,
                status TEXT NOT NULL,
                expires_at TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS team_credentials (
                team_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL UNIQUE,
                client_secret_hash TEXT NOT NULL,
                secret_version INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                last_rotated_at TEXT NOT NULL,
                FOREIGN KEY(team_id) REFERENCES teams(team_id)
            );

            CREATE TABLE IF NOT EXISTS team_policies (
                team_id TEXT PRIMARY KEY,
                allow_frame_vision INTEGER NOT NULL,
                allow_script_analysis INTEGER NOT NULL,
                allow_rewrite_script INTEGER NOT NULL,
                allow_first_frame_image INTEGER NOT NULL,
                allow_video_generate INTEGER NOT NULL,
                allow_debug INTEGER NOT NULL,
                max_requests_per_day INTEGER NOT NULL,
                max_requests_per_minute INTEGER NOT NULL,
                max_video_duration_seconds INTEGER NOT NULL,
                max_frame_count INTEGER NOT NULL,
                allowed_prompt_labels_json TEXT NOT NULL,
                allowed_models_json TEXT NOT NULL,
                FOREIGN KEY(team_id) REFERENCES teams(team_id)
            );

            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id TEXT,
                endpoint TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                success INTEGER NOT NULL,
                error_message TEXT,
                model_name TEXT,
                prompt_name TEXT,
                request_units INTEGER NOT NULL,
                duration_seconds REAL NOT NULL,
                metadata_json TEXT NOT NULL
            );
            """
        )
        _ensure_team_policy_columns(conn)
        conn.commit()


def create_team(
    database_path: Path,
    *,
    team_name: str,
    team_id: str = "",
    tenant_scope: str = "",
    expires_at: str = "",
) -> tuple[TeamRecord, GeneratedCredential]:
    init_db(database_path)
    created_at = utc_now().isoformat()
    team_id = team_id.strip() or generate_team_id()
    tenant_scope = tenant_scope.strip() or team_id
    credential = generate_credential()

    with connect_db(database_path) as conn:
        conn.execute(
            """
            INSERT INTO teams (team_id, team_name, tenant_scope, status, expires_at, created_at)
            VALUES (?, ?, ?, 'active', ?, ?)
            """,
            (team_id, team_name.strip(), tenant_scope, expires_at.strip() or None, created_at),
        )
        conn.execute(
            """
            INSERT INTO team_credentials (team_id, client_id, client_secret_hash, secret_version, created_at, last_rotated_at)
            VALUES (?, ?, ?, 1, ?, ?)
            """,
            (team_id, credential.client_id, credential.client_secret_hash, created_at, created_at),
        )
        conn.execute(
            """
            INSERT INTO team_policies (
                team_id, allow_frame_vision, allow_script_analysis, allow_rewrite_script, allow_first_frame_image, allow_video_generate, allow_debug,
                max_requests_per_day, max_requests_per_minute, max_video_duration_seconds, max_frame_count,
                allowed_prompt_labels_json, allowed_models_json
            )
            VALUES (?, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, '[]', '[]')
            """,
            (team_id,),
        )
        conn.commit()

    team = get_team_by_id(database_path, team_id)
    if team is None:
        raise RuntimeError("Team creation succeeded but team could not be reloaded.")
    return team, credential


def get_team_by_id(database_path: Path, team_id: str) -> TeamRecord | None:
    init_db(database_path)
    with connect_db(database_path) as conn:
        row = conn.execute(
            """
            SELECT
                t.team_id, t.team_name, t.tenant_scope, t.status, t.expires_at,
                c.client_id, c.client_secret_hash, c.secret_version,
                p.allow_frame_vision, p.allow_script_analysis, p.allow_debug,
                p.allow_rewrite_script, p.allow_first_frame_image, p.allow_video_generate,
                p.max_requests_per_day, p.max_requests_per_minute,
                p.max_video_duration_seconds, p.max_frame_count,
                p.allowed_prompt_labels_json, p.allowed_models_json
            FROM teams t
            JOIN team_credentials c ON c.team_id = t.team_id
            JOIN team_policies p ON p.team_id = t.team_id
            WHERE t.team_id = ?
            """,
            (team_id,),
        ).fetchone()
    return _row_to_team(row) if row else None


def get_team_by_credentials(database_path: Path, team_id: str, client_id: str) -> TeamRecord | None:
    init_db(database_path)
    with connect_db(database_path) as conn:
        row = conn.execute(
            """
            SELECT
                t.team_id, t.team_name, t.tenant_scope, t.status, t.expires_at,
                c.client_id, c.client_secret_hash, c.secret_version,
                p.allow_frame_vision, p.allow_script_analysis, p.allow_debug,
                p.allow_rewrite_script, p.allow_first_frame_image, p.allow_video_generate,
                p.max_requests_per_day, p.max_requests_per_minute,
                p.max_video_duration_seconds, p.max_frame_count,
                p.allowed_prompt_labels_json, p.allowed_models_json
            FROM teams t
            JOIN team_credentials c ON c.team_id = t.team_id
            JOIN team_policies p ON p.team_id = t.team_id
            WHERE t.team_id = ? AND c.client_id = ?
            """,
            (team_id, client_id),
        ).fetchone()
    return _row_to_team(row) if row else None


def list_teams(database_path: Path) -> list[TeamRecord]:
    init_db(database_path)
    with connect_db(database_path) as conn:
        rows = conn.execute(
            """
            SELECT
                t.team_id, t.team_name, t.tenant_scope, t.status, t.expires_at,
                c.client_id, c.client_secret_hash, c.secret_version,
                p.allow_frame_vision, p.allow_script_analysis, p.allow_debug,
                p.allow_rewrite_script, p.allow_first_frame_image, p.allow_video_generate,
                p.max_requests_per_day, p.max_requests_per_minute,
                p.max_video_duration_seconds, p.max_frame_count,
                p.allowed_prompt_labels_json, p.allowed_models_json
            FROM teams t
            JOIN team_credentials c ON c.team_id = t.team_id
            JOIN team_policies p ON p.team_id = t.team_id
            ORDER BY t.created_at ASC
            """
        ).fetchall()
    return [_row_to_team(row) for row in rows]


def set_team_policy(
    database_path: Path,
    *,
    team_id: str,
    allow_frame_vision: bool | None = None,
    allow_script_analysis: bool | None = None,
    allow_rewrite_script: bool | None = None,
    allow_first_frame_image: bool | None = None,
    allow_video_generate: bool | None = None,
    allow_debug: bool | None = None,
    max_requests_per_day: int | None = None,
    max_requests_per_minute: int | None = None,
    max_video_duration_seconds: int | None = None,
    max_frame_count: int | None = None,
    allowed_prompt_labels: list[str] | None = None,
    allowed_models: list[str] | None = None,
) -> TeamRecord:
    init_db(database_path)
    current = get_team_by_id(database_path, team_id)
    if current is None:
        raise ValueError(f"Team not found: {team_id}")

    with connect_db(database_path) as conn:
        conn.execute(
            """
            UPDATE team_policies
            SET allow_frame_vision = ?,
                allow_script_analysis = ?,
                allow_rewrite_script = ?,
                allow_first_frame_image = ?,
                allow_video_generate = ?,
                allow_debug = ?,
                max_requests_per_day = ?,
                max_requests_per_minute = ?,
                max_video_duration_seconds = ?,
                max_frame_count = ?,
                allowed_prompt_labels_json = ?,
                allowed_models_json = ?
            WHERE team_id = ?
            """,
            (
                int(current.allow_frame_vision if allow_frame_vision is None else allow_frame_vision),
                int(current.allow_script_analysis if allow_script_analysis is None else allow_script_analysis),
                int(current.allow_rewrite_script if allow_rewrite_script is None else allow_rewrite_script),
                int(current.allow_first_frame_image if allow_first_frame_image is None else allow_first_frame_image),
                int(current.allow_video_generate if allow_video_generate is None else allow_video_generate),
                int(current.allow_debug if allow_debug is None else allow_debug),
                current.max_requests_per_day if max_requests_per_day is None else max_requests_per_day,
                current.max_requests_per_minute if max_requests_per_minute is None else max_requests_per_minute,
                current.max_video_duration_seconds if max_video_duration_seconds is None else max_video_duration_seconds,
                current.max_frame_count if max_frame_count is None else max_frame_count,
                json.dumps(current.allowed_prompt_labels if allowed_prompt_labels is None else allowed_prompt_labels, ensure_ascii=False),
                json.dumps(current.allowed_models if allowed_models is None else allowed_models, ensure_ascii=False),
                team_id,
            ),
        )
        conn.commit()

    updated = get_team_by_id(database_path, team_id)
    if updated is None:
        raise RuntimeError(f"Failed to reload team after policy update: {team_id}")
    return updated


def set_team_status(database_path: Path, *, team_id: str, status: str) -> TeamRecord:
    if status not in {"active", "suspended", "revoked"}:
        raise ValueError("status must be one of: active, suspended, revoked")
    init_db(database_path)
    with connect_db(database_path) as conn:
        cursor = conn.execute("UPDATE teams SET status = ? WHERE team_id = ?", (status, team_id))
        if cursor.rowcount == 0:
            raise ValueError(f"Team not found: {team_id}")
        conn.commit()
    updated = get_team_by_id(database_path, team_id)
    if updated is None:
        raise RuntimeError(f"Failed to reload team after status update: {team_id}")
    return updated


def rotate_team_secret(database_path: Path, *, team_id: str) -> tuple[TeamRecord, GeneratedCredential]:
    init_db(database_path)
    current = get_team_by_id(database_path, team_id)
    if current is None:
        raise ValueError(f"Team not found: {team_id}")

    credential = generate_credential()
    now = utc_now().isoformat()
    with connect_db(database_path) as conn:
        conn.execute(
            """
            UPDATE team_credentials
            SET client_id = ?, client_secret_hash = ?, secret_version = ?, last_rotated_at = ?
            WHERE team_id = ?
            """,
            (credential.client_id, credential.client_secret_hash, current.secret_version + 1, now, team_id),
        )
        conn.commit()

    updated = get_team_by_id(database_path, team_id)
    if updated is None:
        raise RuntimeError(f"Failed to reload team after secret rotation: {team_id}")
    return updated, credential


def count_requests_since(database_path: Path, *, team_id: str, endpoint: str, since_dt: datetime) -> int:
    init_db(database_path)
    with connect_db(database_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS count
            FROM request_logs
            WHERE team_id = ? AND endpoint = ? AND created_at >= ?
            """,
            (team_id, endpoint, since_dt.isoformat()),
        ).fetchone()
    return int(row["count"]) if row else 0


def log_request(
    database_path: Path,
    *,
    team_id: str | None,
    endpoint: str,
    status_code: int,
    success: bool,
    error_message: str = "",
    model_name: str = "",
    prompt_name: str = "",
    request_units: int = 0,
    duration_seconds: float = 0.0,
    metadata: dict | None = None,
) -> None:
    init_db(database_path)
    with connect_db(database_path) as conn:
        conn.execute(
            """
            INSERT INTO request_logs (
                team_id, endpoint, created_at, status_code, success, error_message,
                model_name, prompt_name, request_units, duration_seconds, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                team_id,
                endpoint,
                utc_now().isoformat(),
                status_code,
                int(success),
                error_message,
                model_name,
                prompt_name,
                request_units,
                duration_seconds,
                json.dumps(metadata or {}, ensure_ascii=False),
            ),
        )
        conn.commit()


def is_team_expired(team: TeamRecord) -> bool:
    if not team.expires_at:
        return False
    try:
        expires_at = datetime.fromisoformat(team.expires_at)
    except ValueError:
        return True
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at <= utc_now()


def current_day_window() -> datetime:
    now = utc_now()
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def current_minute_window() -> datetime:
    return utc_now() - timedelta(minutes=1)


def _row_to_team(row: sqlite3.Row) -> TeamRecord:
    return TeamRecord(
        team_id=row["team_id"],
        team_name=row["team_name"],
        tenant_scope=row["tenant_scope"],
        status=row["status"],
        expires_at=row["expires_at"],
        client_id=row["client_id"],
        client_secret_hash=row["client_secret_hash"],
        secret_version=int(row["secret_version"]),
        allow_frame_vision=bool(row["allow_frame_vision"]),
        allow_script_analysis=bool(row["allow_script_analysis"]),
        allow_rewrite_script=bool(row["allow_rewrite_script"]),
        allow_first_frame_image=bool(row["allow_first_frame_image"]),
        allow_video_generate=bool(row["allow_video_generate"]),
        allow_debug=bool(row["allow_debug"]),
        max_requests_per_day=int(row["max_requests_per_day"]),
        max_requests_per_minute=int(row["max_requests_per_minute"]),
        max_video_duration_seconds=int(row["max_video_duration_seconds"]),
        max_frame_count=int(row["max_frame_count"]),
        allowed_prompt_labels=_parse_json_list(row["allowed_prompt_labels_json"]),
        allowed_models=_parse_json_list(row["allowed_models_json"]),
    )


def _parse_json_list(raw_value: str) -> list[str]:
    try:
        parsed = json.loads(raw_value or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def _ensure_team_policy_columns(conn: sqlite3.Connection) -> None:
    existing_columns = {
        str(row["name"]).strip()
        for row in conn.execute("PRAGMA table_info(team_policies)").fetchall()
    }
    column_specs = {
        "allow_rewrite_script": "INTEGER NOT NULL DEFAULT 0",
        "allow_first_frame_image": "INTEGER NOT NULL DEFAULT 0",
        "allow_video_generate": "INTEGER NOT NULL DEFAULT 0",
    }
    for column_name, column_spec in column_specs.items():
        if column_name not in existing_columns:
            conn.execute(f"ALTER TABLE team_policies ADD COLUMN {column_name} {column_spec}")
