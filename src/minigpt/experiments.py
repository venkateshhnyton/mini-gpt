"""SQLite-backed experiment, run, metric, checkpoint, and generation-history tracking."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB = Path("artifacts/experiments.db")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ExperimentStore:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or os.getenv("MINIGPT_DB_PATH", str(DEFAULT_DB)))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '[]',
                model_config_json TEXT NOT NULL,
                training_config_json TEXT NOT NULL,
                corpus TEXT NOT NULL DEFAULT 'the_verdict.txt',
                status TEXT NOT NULL DEFAULT 'created',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                training_config_json TEXT NOT NULL,
                model_config_json TEXT NOT NULL,
                result_json TEXT,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                epoch INTEGER NOT NULL,
                step INTEGER NOT NULL,
                train_loss REAL,
                val_loss REAL,
                train_perplexity REAL,
                val_perplexity REAL,
                learning_rate REAL,
                tokens_seen INTEGER,
                duration_seconds REAL,
                checkpoint TEXT
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                id TEXT PRIMARY KEY,
                run_id TEXT REFERENCES runs(id) ON DELETE SET NULL,
                experiment_id TEXT REFERENCES experiments(id) ON DELETE SET NULL,
                path TEXT NOT NULL UNIQUE,
                epoch INTEGER,
                step INTEGER,
                train_loss REAL,
                val_loss REAL,
                is_best INTEGER NOT NULL DEFAULT 0,
                file_size_bytes INTEGER,
                model_config_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS generations (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                checkpoint_id TEXT,
                source TEXT NOT NULL,
                prompt TEXT NOT NULL,
                generated_text TEXT NOT NULL,
                full_text TEXT NOT NULL,
                params_json TEXT NOT NULL,
                result_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);
            CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id, epoch);
            CREATE INDEX IF NOT EXISTS idx_generations_created ON generations(created_at DESC);
            """)

    # --- Experiments -----------------------------------------------------
    def create_experiment(
        self,
        name: str,
        model_config: dict[str, Any],
        training_config: dict[str, Any],
        description: str = "",
        tags: list[str] | None = None,
        corpus: str = "the_verdict.txt",
    ) -> dict[str, Any]:
        eid = new_id("exp")
        ts = now_iso()
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO experiments
                   (id, name, description, tags, model_config_json, training_config_json,
                    corpus, status, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (eid, name, description, json.dumps(tags or []),
                 json.dumps(model_config), json.dumps(training_config),
                 corpus, "created", ts, ts),
            )
        return self.get_experiment(eid)

    def _row_to_experiment(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["tags"] = json.loads(d["tags"])
        d["model_config"] = json.loads(d.pop("model_config_json"))
        d["training_config"] = json.loads(d.pop("training_config_json"))
        return d

    def get_experiment(self, eid: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()
        return self._row_to_experiment(row) if row else None

    def list_experiments(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_experiment(r) for r in rows]

    def update_experiment(self, eid: str, **fields: Any) -> dict[str, Any]:
        allowed = {"name", "description", "tags", "status", "corpus",
                   "model_config", "training_config"}
        sets, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k in ("tags", "model_config", "training_config"):
                v = json.dumps(v)
            sets.append(f"{k}=?")
            vals.append(v)
        if not sets:
            return self.get_experiment(eid)
        sets.append("updated_at=?")
        vals.extend([now_iso(), eid])
        with self.connect() as conn:
            conn.execute(f"UPDATE experiments SET {','.join(sets)} WHERE id=?", vals)
        return self.get_experiment(eid)

    def delete_experiment(self, eid: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM experiments WHERE id=?", (eid,))
        return cur.rowcount > 0

    # --- Runs & metrics ---------------------------------------------------
    def start_run(
        self, experiment_id: str, training_config: dict[str, Any], model_config: dict[str, Any]
    ) -> dict[str, Any]:
        rid = new_id("run")
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO runs (id, experiment_id, status, started_at,
                   training_config_json, model_config_json)
                   VALUES (?,?,?,?,?,?)""",
                (rid, experiment_id, "running", now_iso(),
                 json.dumps(training_config), json.dumps(model_config)),
            )
            conn.execute(
                "UPDATE experiments SET status='running', updated_at=? WHERE id=?",
                (now_iso(), experiment_id),
            )
        return self.get_run(rid)

    def _row_to_run(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["training_config"] = json.loads(d.pop("training_config_json"))
        d["model_config"] = json.loads(d.pop("model_config_json"))
        d["result"] = json.loads(d.pop("result_json")) if d["result_json"] else None
        return d

    def get_run(self, rid: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        return self._row_to_run(row) if row else None

    def list_runs(self, experiment_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if experiment_id:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE experiment_id=? ORDER BY started_at DESC",
                    (experiment_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM runs ORDER BY started_at DESC").fetchall()
        return [self._row_to_run(r) for r in rows]

    def finish_run(
        self, rid: str, status: str, result: dict[str, Any] | None = None, error: str | None = None
    ) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT experiment_id FROM runs WHERE id=?", (rid,)).fetchone()
            conn.execute(
                """UPDATE runs SET status=?, finished_at=?, result_json=?, error=? WHERE id=?""",
                (status, now_iso(), json.dumps(result) if result else None, error, rid),
            )
            if row:
                conn.execute(
                    "UPDATE experiments SET status=?, updated_at=? WHERE id=?",
                    (status if status != "cancelled" else "created", now_iso(), row["experiment_id"]),
                )
        return self.get_run(rid)

    def add_metric(self, run_id: str, point: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO metrics (run_id, epoch, step, train_loss, val_loss,
                   train_perplexity, val_perplexity, learning_rate, tokens_seen,
                   duration_seconds, checkpoint)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (run_id, point.get("epoch"), point.get("step"),
                 point.get("train_loss"), point.get("val_loss"),
                 point.get("train_perplexity"), point.get("val_perplexity"),
                 point.get("learning_rate"), point.get("tokens_seen"),
                 point.get("duration_seconds"), point.get("checkpoint")),
            )

    def get_metrics(self, run_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM metrics WHERE run_id=? ORDER BY epoch, step", (run_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_metrics(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT m.*, r.experiment_id FROM metrics m
                   JOIN runs r ON r.id = m.run_id ORDER BY m.epoch, m.step"""
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Checkpoints ------------------------------------------------------
    def register_checkpoint(
        self,
        path: str,
        run_id: str | None = None,
        experiment_id: str | None = None,
        epoch: int | None = None,
        step: int | None = None,
        train_loss: float | None = None,
        val_loss: float | None = None,
        is_best: bool = False,
        model_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cid = new_id("ckpt")
        p = Path(path)
        size = p.stat().st_size if p.is_file() else None
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO checkpoints (id, run_id, experiment_id, path, epoch, step,
                   train_loss, val_loss, is_best, file_size_bytes, model_config_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (cid, run_id, experiment_id, str(p), epoch, step, train_loss, val_loss,
                 int(is_best), size, json.dumps(model_config) if model_config else None, now_iso()),
            )
        return self.get_checkpoint(cid)

    def get_checkpoint(self, cid: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE id=?", (cid,)).fetchone()
        return dict(row) if row else None

    def get_checkpoint_by_path(self, path: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE path=?", (path,)).fetchone()
        return dict(row) if row else None

    def list_checkpoints(self, experiment_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if experiment_id:
                rows = conn.execute(
                    "SELECT * FROM checkpoints WHERE experiment_id=? ORDER BY created_at DESC",
                    (experiment_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM checkpoints ORDER BY created_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]

    def prune_checkpoints(self, keep_best_per_run: bool = True) -> dict[str, Any]:
        """Remove superseded epoch checkpoints (DB row + file) to conserve disk on small machines."""
        rows = self.list_checkpoints()
        protected: set[str] = set()
        if keep_best_per_run:
            best_by_run: dict[str, dict[str, Any]] = {}
            for r in rows:
                if not r["run_id"]:
                    protected.add(r["id"])
                    continue
                key = r["run_id"]
                current = best_by_run.get(key)
                if (current is None or (r["is_best"] and not current["is_best"])
                        or (r["is_best"] == current["is_best"]
                            and (r["val_loss"] or float("inf")) < (current["val_loss"] or float("inf")))):
                    best_by_run[key] = r
            protected.update(r["id"] for r in best_by_run.values())
        removed: list[str] = []
        for r in rows:
            if r["id"] in protected:
                continue
            p = Path(r["path"])
            # Only delete files that the training loop generated inside artifacts/checkpoints.
            try:
                inside = p.resolve().is_relative_to(Path("artifacts/checkpoints").resolve())
            except Exception:
                inside = False
            if inside and p.name.startswith("run_") and p.is_file():
                p.unlink()
            with self.connect() as conn:
                conn.execute("DELETE FROM checkpoints WHERE id=?", (r["id"],))
            removed.append(r["id"])
        return {"removed": len(removed), "ids": removed}

    # --- Generation history ----------------------------------------------
    def add_generation(
        self,
        prompt: str,
        result: dict[str, Any],
        params: dict[str, Any],
        source: str = "minigpt",
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        gid = new_id("gen")
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO generations (id, created_at, checkpoint_id, source, prompt,
                   generated_text, full_text, params_json, result_json)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (gid, now_iso(), checkpoint_id, source, prompt,
                 result.get("generated_text", ""), result.get("full_text", ""),
                 json.dumps(params), json.dumps(result)),
            )
        return self.get_generation(gid)

    def get_generation(self, gid: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM generations WHERE id=?", (gid,)).fetchone()
        return self._row_to_generation(row) if row else None

    def _row_to_generation(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["params"] = json.loads(d.pop("params_json"))
        d["result"] = json.loads(d.pop("result_json"))
        return d

    def list_generations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM generations ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_generation(r) for r in rows]


# Shared store instance for the API.
store = ExperimentStore()
