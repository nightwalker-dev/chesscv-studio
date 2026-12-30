"""SQLite database (stdlib sqlite3) for users, game history, stats, and replay."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class Database:
    def __init__(self, path: Union[str, Path] = "data/chesscv.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._ensure_default_user()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    avatar_color TEXT NOT NULL DEFAULT '#7c6cf0',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS games (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    player_color TEXT NOT NULL,
                    engine_level INTEGER NOT NULL,
                    time_control TEXT NOT NULL,
                    result TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    termination TEXT NOT NULL,
                    moves_count INTEGER NOT NULL,
                    duration_sec REAL NOT NULL,
                    pgn TEXT NOT NULL,
                    moves_json TEXT NOT NULL,
                    played_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )

    def _ensure_default_user(self) -> None:
        if not self.list_users():
            self.create_user("Player 1", "#7c6cf0")

    def list_users(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, name, avatar_color, created_at FROM users ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def get_user(self, user_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, avatar_color, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def create_user(self, name: str, avatar_color: str = "#7c6cf0") -> Dict[str, Any]:
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO users (name, avatar_color, created_at) VALUES (?, ?, ?)",
                (name.strip(), avatar_color.strip() or "#7c6cf0", now),
            )
            uid = int(cur.lastrowid)
        return {"id": uid, "name": name.strip(), "avatar_color": avatar_color.strip() or "#7c6cf0", "created_at": now}

    def update_user(self, user_id: int, name: Optional[str] = None, avatar_color: Optional[str] = None) -> Optional[Dict[str, Any]]:
        existing = self.get_user(user_id)
        if not existing:
            return None
        new_name = name.strip() if name else existing["name"]
        new_color = avatar_color.strip() if avatar_color else existing["avatar_color"]
        with self._connect() as conn:
            conn.execute("UPDATE users SET name = ?, avatar_color = ? WHERE id = ?", (new_name, new_color, user_id))
        return self.get_user(user_id)

    def delete_user(self, user_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            return cur.rowcount > 0

    def record_game(
        self,
        *,
        user_id: int,
        player_color: str,
        engine_level: int,
        time_control: str,
        result: str,
        outcome: str,  # win | loss | draw | in_progress
        termination: str,
        moves_count: int,
        duration_sec: float,
        pgn: str,
        moves: List[Dict[str, Any]],
        game_id: Optional[int] = None,
    ) -> int:
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            if game_id is not None:
                cur = conn.execute(
                    """
                    UPDATE games
                    SET result = ?, outcome = ?, termination = ?, moves_count = ?,
                        duration_sec = ?, pgn = ?, moves_json = ?, played_at = ?
                    WHERE id = ?
                    """,
                    (
                        result, outcome, termination, int(moves_count),
                        round(float(duration_sec), 1), pgn, json.dumps(moves), now, int(game_id),
                    ),
                )
                if cur.rowcount > 0:
                    return int(game_id)
            cur = conn.execute(
                """
                INSERT INTO games (
                    user_id, player_color, engine_level, time_control,
                    result, outcome, termination, moves_count, duration_sec,
                    pgn, moves_json, played_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id, player_color, int(engine_level), time_control,
                    result, outcome, termination, int(moves_count), round(float(duration_sec), 1),
                    pgn, json.dumps(moves), now,
                ),
            )
            return int(cur.lastrowid)

    def list_games(self, user_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    "SELECT id, user_id, player_color, engine_level, time_control, result, outcome, termination, moves_count, duration_sec, played_at FROM games WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, user_id, player_color, engine_level, time_control, result, outcome, termination, moves_count, duration_sec, played_at FROM games ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_game(self, game_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM games WHERE id = ?", (game_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["moves"] = json.loads(d.pop("moves_json", "[]"))
            return d

    def get_user_stats(self, user_id: int) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT player_color, engine_level, outcome, moves_count, duration_sec, played_at FROM games WHERE user_id = ? AND outcome != 'in_progress' ORDER BY id ASC",
                (user_id,),
            ).fetchall()

        total = len(rows)
        wins = sum(1 for r in rows if r["outcome"] == "win")
        losses = sum(1 for r in rows if r["outcome"] == "loss")
        draws = sum(1 for r in rows if r["outcome"] == "draw")
        win_rate = round((wins / total) * 100.0, 1) if total else 0.0
        avg_len = round(sum(r["moves_count"] for r in rows) / total, 1) if total else 0.0

        # Current win streak (from most recent)
        streak = 0
        for r in reversed(rows):
            if r["outcome"] == "win":
                streak += 1
            else:
                break

        by_level: Dict[str, Dict[str, int]] = {}
        by_color: Dict[str, Dict[str, int]] = {
            "white": {"win": 0, "loss": 0, "draw": 0},
            "black": {"win": 0, "loss": 0, "draw": 0},
        }
        trend: List[Dict[str, Any]] = []
        cum_wins = 0
        for idx, r in enumerate(rows, start=1):
            lvl_k = str(r["engine_level"])
            by_level.setdefault(lvl_k, {"win": 0, "loss": 0, "draw": 0})[r["outcome"]] += 1
            col_k = r["player_color"] if r["player_color"] in by_color else "white"
            by_color[col_k][r["outcome"]] += 1
            if r["outcome"] == "win":
                cum_wins += 1
            trend.append({
                "game": idx,
                "date": r["played_at"][:10],
                "win_rate": round((cum_wins / idx) * 100.0, 1),
                "outcome": r["outcome"],
            })

        return {
            "user_id": user_id,
            "games": total,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": win_rate,
            "streak": streak,
            "avg_game_length": avg_len,
            "by_level": by_level,
            "by_color": by_color,
            "trend": trend[-30:],
        }

    def export_all(self) -> Dict[str, Any]:
        with self._connect() as conn:
            users = [dict(r) for r in conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()]
            games = [dict(r) for r in conn.execute("SELECT * FROM games ORDER BY id ASC").fetchall()]
        return {"users": users, "games": games}

    def import_all(self, payload: Dict[str, Any]) -> Dict[str, int]:
        added_users = 0
        added_games = 0
        user_id_map: Dict[int, int] = {}
        with self._connect() as conn:
            for u in payload.get("users", []):
                row = conn.execute("SELECT id FROM users WHERE name = ?", (u["name"],)).fetchone()
                if row:
                    user_id_map[int(u["id"])] = int(row["id"])
                else:
                    cur = conn.execute(
                        "INSERT INTO users (name, avatar_color, created_at) VALUES (?, ?, ?)",
                        (u["name"], u.get("avatar_color", "#7c6cf0"), u.get("created_at", dt.datetime.now().isoformat(timespec="seconds"))),
                    )
                    user_id_map[int(u["id"])] = int(cur.lastrowid)
                    added_users += 1
            for g in payload.get("games", []):
                mapped_uid = user_id_map.get(int(g["user_id"]))
                if mapped_uid is None:
                    continue
                conn.execute(
                    """
                    INSERT INTO games (
                        user_id, player_color, engine_level, time_control,
                        result, outcome, termination, moves_count, duration_sec,
                        pgn, moves_json, played_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mapped_uid, g["player_color"], int(g["engine_level"]), g["time_control"],
                        g["result"], g["outcome"], g["termination"], int(g["moves_count"]), float(g["duration_sec"]),
                        g["pgn"], g.get("moves_json", "[]"), g.get("played_at", dt.datetime.now().isoformat(timespec="seconds")),
                    ),
                )
                added_games += 1
        return {"users_added": added_users, "games_added": added_games}
