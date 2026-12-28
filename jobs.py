"""One CPU worker. Each checkpoint is an atomic SQLite commit."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import queue
import sqlite3
import threading
import time
import traceback
from pathlib import Path

import engine
from datasets import encode, fingerprint, parse, validate, require

ROOT = Path(__file__).resolve().parent
ACTIVE = ("queued", "running", "canceling")


class Stopped(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Lab:
    def __init__(self, directory, demo=True):
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = (directory / 'worker.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("A worker already owns this state directory.") from None
        self.file = directory / "lab.sqlite"
        self.queue = queue.Queue()
        self.closing = threading.Event()
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, meta TEXT, body BLOB);
            CREATE TABLE IF NOT EXISTS cache(id TEXT PRIMARY KEY, digest TEXT, body BLOB);
            CREATE TABLE IF NOT EXISTS jobs(
                id INTEGER PRIMARY KEY, config TEXT, created TEXT, status TEXT,
                stage TEXT DEFAULT '', done INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
                attempts INTEGER DEFAULT 1, error TEXT, report BLOB);
            UPDATE jobs SET status='interrupted',error='Worker stopped. Resume from saved stages.'
                WHERE status IN ('running','queued','canceling');
            """)
            empty = not db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone()
        for line in (ROOT / 'data/SHA256SUMS').read_text().splitlines():
            digest, filename = line.split()
            raw = (ROOT / "data" / filename).read_bytes()
            require(fingerprint(raw) == digest, "Bundled manifest digest mismatch.")
            meta = self.ingest(parse(raw))
            if filename == "optdigits.json":
                self.default = meta["id"]
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()
        if empty and demo:
            self.submit(dict(dataset=self.default, methods=list(engine.METHODS), seed=42,
                             percent=100, passes=3, fresh=False))

    def close(self):
        self.closing.set()
        self.queue.put(None)
        self.worker.join()
        self.lock.close()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.file, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def ingest(self, obj):
        meta, body = validate(obj)
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO datasets VALUES(?,?,?)", (meta["id"], json.dumps(meta), body))
        return meta

    def state(self):
        with self.connect() as db:
            data = [json.loads(r[0]) for r in db.execute("SELECT meta FROM datasets ORDER BY rowid")]
            jobs = [dict(row) for row in db.execute("""SELECT id,config,created,status,stage,done,total,
                    attempts,error FROM jobs ORDER BY id DESC""")]
            for job in jobs:
                job["config"] = json.loads(job["config"])
        return dict(datasets=data, jobs=jobs, methods=engine.METHODS, default=self.default)

    def manifest(self, uid):
        with self.connect() as db:
            row = db.execute("SELECT body FROM datasets WHERE id=?", (uid,)).fetchone()
            if not row:
                raise KeyError
            require(fingerprint(row[0]) == uid, "Stored manifest damaged. Restore a verified backup.")
            return row[0]

    def report(self, uid):
        with self.connect() as db:
            row = db.execute("SELECT report FROM jobs WHERE id=? AND status='complete'", (uid,)).fetchone()
            if not row:
                raise KeyError
            return row[0]

    def submit(self, cfg):
        engine.settings(cfg)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            require(db.execute("SELECT 1 FROM datasets WHERE id=?", (cfg["dataset"],)).fetchone(), "Unknown dataset.")
            require(db.execute("SELECT count(*) FROM jobs WHERE status IN ('running','queued')").fetchone()[0] < 12,
                    "Queue is full. Try again after a run completes.")
            uid = db.execute("INSERT INTO jobs(config,created,status) VALUES(?,?,'queued')",
                             (json.dumps(cfg), now())).lastrowid
        self.queue.put(uid)
        return dict(id=uid)

    def action(self, uid, operation):
        with self.connect() as db:
            if operation == "cancel":
                result = db.execute("""UPDATE jobs SET status=CASE status WHEN 'queued' THEN 'canceled'
                    ELSE 'canceling' END WHERE id=? AND status IN ('queued','running')""", (uid,))
            else:
                require(operation == "resume", "Unsupported operation.")
                result = db.execute("""UPDATE jobs SET status='queued',attempts=attempts+1,error=NULL,
                    done=0,total=0,stage='' WHERE id=? AND status IN ('canceled','interrupted','failed')""", (uid,))
            require(result.rowcount == 1, "Run state changed. Refresh and try again.")
        if operation == "resume":
            self.queue.put(uid)
        return dict(id=uid)

    def work(self):
        while (uid := self.queue.get()) is not None:
            if self.closing.is_set():
                return
            with self.connect() as db:
                with db:
                    if not db.execute("UPDATE jobs SET status='running' WHERE id=? AND status='queued'", (uid,)).rowcount:
                        continue
                try:
                    self.process(db, uid)
                except Stopped:
                    status = "interrupted" if self.closing.is_set() else "canceled"
                    db.execute("UPDATE jobs SET status=? WHERE id=?", (status, uid))
                except Exception as exc:
                    traceback.print_exc()
                    message = str(exc) if isinstance(exc, ValueError) else "Worker error. Check the server log and resume."
                    db.execute("UPDATE jobs SET status='failed',error=? WHERE id=?", (message, uid))

    def process(self, db, uid):
        def progress(title, done, total):
            with db:
                db.execute("UPDATE jobs SET stage=?,done=?,total=? WHERE id=?", (title, done, total, uid))

        def check():
            if self.closing.is_set() or db.execute("SELECT status FROM jobs WHERE id=?", (uid,)).fetchone()[0] != 'running':
                raise Stopped

        start = time.perf_counter()
        row = db.execute("SELECT * FROM jobs WHERE id=?", (uid,)).fetchone()
        cfg = json.loads(row["config"])
        data = parse(self.manifest(cfg["dataset"]))
        meta, _ = validate(data)
        result = engine.execute(db, meta, data, cfg, progress, check)
        result.update(id=uid, created=row["created"], finished=now(), attempts=row["attempts"],
                      elapsed_ms=round(1000*(time.perf_counter()-start), 2))
        if not db.execute("""UPDATE jobs SET report=?,status='complete',stage='Complete',done=total
                WHERE id=? AND status='running'""", (encode(result), uid)).rowcount:
            raise Stopped
