"""Local safety dashboard (D2 task 4). Runs on the site PC only, binds to localhost.

  streamlit run dashboard/app.py --server.address 127.0.0.1

Shows each alert with its face-blurred snapshot, timestamp, zone and track ID.
The safety officer can mark an alert as confirmed or false alarm; those labels
feed the false-alarm-per-hour figure. Access is limited to the site PC account
(see docs/privacy_and_retention.md).
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import ROOT, load_cfg  # noqa: E402
from ppemon.store import AlertStore  # noqa: E402

cfg = load_cfg()
DB = ROOT / cfg["storage"]["db"]
st.set_page_config(page_title="PPE Safety Alerts", layout="wide")
st.title("PPE compliance alerts")

store = AlertStore(DB, ROOT / cfg["storage"]["snapshot_dir"], cfg["storage"]["retention_days"])
purged = store.purge()
con = store.con
df = pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC", con)

with st.sidebar:
    st.caption(f"Database: {DB.name} · retention {cfg['storage']['retention_days']} days")
    if purged:
        st.info(f"Purged {purged} expired alerts")
    vio = st.multiselect("Violation", sorted(df["violation"].unique()) if len(df) else [],
                         default=sorted(df["violation"].unique()) if len(df) else [])
    zones = st.multiselect("Zone", sorted(df["zone"].unique()) if len(df) else [],
                           default=sorted(df["zone"].unique()) if len(df) else [])
    show = st.radio("Status", ["all", "new", "confirmed", "false alarm"])
    st.button("Refresh")

if df.empty:
    st.info("No alerts yet. Run `python scripts/run.py --source <video>` to generate some.")
    st.stop()

f = df[df["violation"].isin(vio) & df["zone"].isin(zones)]
f = f if show == "all" else f[f["reviewed"] == {"new": 0, "confirmed": 1, "false alarm": -1}[show]]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Alerts", len(df))
c2.metric("Unreviewed", int((df["reviewed"] == 0).sum()))
c3.metric("Confirmed", int((df["reviewed"] == 1).sum()))
c4.metric("Marked false alarm", int((df["reviewed"] == -1).sum()))

st.dataframe(f[["id", "created_utc", "source", "video_t", "track_id", "violation", "zone", "duration", "reviewed"]],
             hide_index=True, use_container_width=True)

for _, r in f.head(30).iterrows():
    with st.container(border=True):
        a, b = st.columns([2, 1])
        if r["snapshot"] and Path(r["snapshot"]).exists():
            a.image(r["snapshot"], use_container_width=True)
        else:
            a.warning("snapshot expired or missing")
        b.markdown(f"**#{r['id']} · {r['violation'].replace('_', ' ')}**")
        b.write(f"Time (UTC): {r['created_utc']}")
        b.write(f"Camera: {r['source']} @ {r['video_t']:.1f}s")
        b.write(f"Zone: {r['zone']} · Track ID: {r['track_id']} · lasted {r['duration']:.1f}s")
        b.write("Status: " + {0: "new", 1: "confirmed", -1: "false alarm"}[int(r["reviewed"])])
        x, y = b.columns(2)
        if x.button("Confirm", key=f"c{r['id']}"):
            con.execute("UPDATE alerts SET reviewed=1 WHERE id=?", (int(r["id"]),)); con.commit(); st.rerun()
        if y.button("False alarm", key=f"f{r['id']}"):
            con.execute("UPDATE alerts SET reviewed=-1 WHERE id=?", (int(r["id"]),)); con.commit(); st.rerun()
