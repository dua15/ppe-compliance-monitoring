"""Local alert store: SQLite table + face-blurred JPEG snapshots + retention purge.

Nothing here talks to the network. Only blurred snapshots and alert records are
written; raw frames are never saved by the pipeline.
"""
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,      -- wall-clock time the alert was written
    source TEXT NOT NULL,           -- camera / video name
    video_t REAL NOT NULL,          -- seconds into the stream
    track_id INTEGER NOT NULL,
    violation TEXT NOT NULL,        -- no_helmet | no_vest
    zone TEXT NOT NULL,
    duration REAL NOT NULL,
    snapshot TEXT,                  -- path to blurred JPEG
    reviewed INTEGER DEFAULT 0,     -- 0 = new, 1 = confirmed, -1 = false alarm
    note TEXT
);
"""


class AlertStore:
    def __init__(self, db, snapshot_dir, retention_days=30):
        self.db = Path(db)
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.snap_dir = Path(snapshot_dir)
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.con = sqlite3.connect(str(self.db), check_same_thread=False)
        self.con.executescript(SCHEMA)
        self.con.commit()

    def add(self, source, alert, blurred_frame):
        ts = datetime.utcnow()
        x1, y1, x2, y2 = alert["box"]
        img = blurred_frame.copy()
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(img, f"ID {alert['track_id']} {alert['violation']}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        name = f"{ts:%Y%m%d_%H%M%S_%f}_{Path(source).stem}_id{alert['track_id']}_{alert['violation']}.jpg"
        path = self.snap_dir / name
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.con.execute(
            "INSERT INTO alerts(created_utc, source, video_t, track_id, violation, zone, duration, snapshot)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (ts.isoformat(timespec="seconds"), str(source), float(alert["t"]), int(alert["track_id"]),
             alert["violation"], alert["zone"], float(alert["duration"]), str(path)))
        self.con.commit()
        return path

    def purge(self):
        """Delete alert rows and snapshots older than retention_days. Returns number removed."""
        cutoff = (datetime.utcnow() - timedelta(days=self.retention_days)).isoformat(timespec="seconds")
        rows = self.con.execute("SELECT id, snapshot FROM alerts WHERE created_utc < ?", (cutoff,)).fetchall()
        for _, snap in rows:
            if snap:
                Path(snap).unlink(missing_ok=True)
        self.con.execute("DELETE FROM alerts WHERE created_utc < ?", (cutoff,))
        self.con.commit()
        return len(rows)

    def close(self):
        self.con.close()
