"""SQLite-хранилище. Ревизия предотвращает перезапись более свежих данных."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

class Conflict(Exception):
    pass

class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY, revision INTEGER NOT NULL, updated TEXT NOT NULL, state TEXT NOT NULL
            )""")
            conn.commit()

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def insert(self, state):
        with closing(self.connect()) as conn, conn:
            conn.execute("INSERT INTO projects VALUES (?, ?, ?, ?)",
                         (state["id"], state["revision"], state["updated"], json.dumps(state, ensure_ascii=False)))

    def find(self, project_id):
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT state FROM projects WHERE id = ?", (project_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def all(self):
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT state FROM projects ORDER BY updated DESC, id").fetchall()
        return [json.loads(row[0]) for row in rows]

    def delete(self, project_id):
        with closing(self.connect()) as conn, conn:
            return conn.execute("DELETE FROM projects WHERE id = ?", (project_id,)).rowcount == 1

    def update(self, state):
        previous = state["revision"]
        state["revision"] += 1
        try:
            with closing(self.connect()) as conn, conn:
                row = conn.execute("UPDATE projects SET revision = ?, updated = ?, state = ? WHERE id = ? AND revision = ?",
                                   (state["revision"], state["updated"], json.dumps(state, ensure_ascii=False),
                                    state["id"], previous))
                if row.rowcount != 1:
                    raise Conflict
        except Exception:
            state["revision"] = previous
            raise
