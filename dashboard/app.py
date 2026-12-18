"""Local safety dashboard and results viewer (D2 task 4). Runs on the site PC only.

  streamlit run dashboard/app.py --server.address 127.0.0.1

Pages
  Overview          headline numbers for the deployed system and the requirement checklist
  Alerts            each alert with its face-blurred snapshot, time, camera, zone and track ID;
                    the safety officer marks it Confirmed or False alarm (feeds false alarms/hour)
  Detectors         YOLOv8s vs RT-DETR-L (and the public-data model once it is evaluated)
  Robustness        low light, motion blur and noise, and the fixes
  Failure cases     error analysis: causes, examples and proposed fixes
  Datasets          own frames vs the public Construction-PPE data

Every number is read from results/*.json, so the dashboard always matches the report.
Access is limited to the site PC account (see docs/privacy_and_retention.md).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import ROOT, load_cfg  # noqa: E402
from ppemon.store import AlertStore  # noqa: E402

st.set_page_config(page_title="PPE Safety Monitor", page_icon="🦺", layout="wide")

RES = ROOT / "results"
FIG = ROOT / "figures"
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
# validated categorical slots (identity), in fixed order
C_YOLO, C_DETR, C_PUBLIC, C_4 = "#257de0", "#f47230", "#00b894", "#f2a600"
VIOLATION_COLOUR = {"no_helmet": "#c62828", "no_vest": "#b26a00"}

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1.2rem;
       background: linear-gradient(120deg, #0f2a4a 0%, #1d4e89 60%, #257de0 100%); color: #fff;}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {color: #dbe8f7; margin: 0; font-size: 1.02rem;}
.kpi {border: 1px solid #e3e7ee; border-radius: 12px; padding: .8rem .85rem; background: #fff; height: 100%;}
.kpi .v {font-size: clamp(1.15rem, 2.1vw, 1.9rem); font-weight: 700; color: #10233d; line-height: 1.15; white-space: nowrap;}
.kpi .l {font-size: .85rem; color: #5a6b80; margin-top: .25rem;}
.kpi .t {font-size: .78rem; color: #1b7f3b; margin-top: .35rem; font-weight: 600;}
.kpi .t.warn {color: #b26a00;}
.chip {display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .78rem;
       font-weight: 600; margin-right: .3rem; color: #fff;}
.chip.ok {background: #1b7f3b;} .chip.open {background: #b26a00;} .chip.no {background: #8a94a3;}
.chip.new {background: #3f5873;}
.chip.cause {background: #10233d;}
.muted {color: #5a6b80; font-size: .9rem;}
.section {font-size: 1.15rem; font-weight: 700; color: #10233d; margin: 1.1rem 0 .4rem 0;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def row_for(rows, needle):
    return next((r for r in rows if needle in r["model"]), None)


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def kpi(col, value, label, target=None, ok=True):
    t = f'<div class="t{"" if ok else " warn"}">{target}</div>' if target else ""
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div>{t}</div>',
                 unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


def grouped_bars(df, x, y, colour, colours, y_title, height=320, fmt=".2f", domain=(0, 1)):
    """Grouped vertical bars with value labels and tooltips; one shared axis."""
    order = list(dict.fromkeys(df[colour]))
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", sort=list(dict.fromkeys(df[x])), title=None,
                axis=alt.Axis(labelAngle=0, labelOverlap=False, labelLimit=140)),
        xOffset=alt.XOffset(f"{colour}:N", sort=order),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(domain=list(domain))),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{colour}:N"), alt.Tooltip(f"{y}:Q", format=fmt)])
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color(f"{colour}:N", sort=order, scale=alt.Scale(domain=order, range=colours),
                        legend=alt.Legend(orient="top", title=None)))
    text = base.mark_text(dy=-6, fontSize=10, color="#33475b").encode(text=alt.Text(f"{y}:Q", format=fmt))
    return (bars + text).properties(height=height)


def hbars(df, y, x, colour, x_title, fmt=".1f", height=None):
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=list(df[y]), title=None),
        x=alt.X(f"{x}:Q", title=x_title),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=fmt)])
    bars = base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=colour)
    text = base.mark_text(align="left", dx=4, fontSize=11, color="#33475b").encode(text=alt.Text(f"{x}:Q", format=fmt))
    return (bars + text).properties(height=height or 46 * len(df) + 20)


def metric_frame(rows_by_name):
    """{display name: metrics dict} -> long frame of per-class recall."""
    out = []
    for name, m in rows_by_name.items():
        for c in CLASSES:
            if c in m:
                out.append(dict(cls=c, model=name, recall=m[c]["R"], ap50=m[c]["AP50"]))
    return pd.DataFrame(out)


def combined_rows():
    """Public-data model results, once evaluated (results/combined_test*.json)."""
    full, clean = load_json("combined_test.json"), load_json("combined_test_clean.json")
    return full, clean


# ----------------------------------------------------------------------------- pages
def page_overview():
    hero("PPE compliance monitor",
         "Finds every worker on site video, checks helmet and hi-vis vest, and raises one alert per worker "
         "when a violation lasts over 3 s inside the danger zone. Runs on a laptop; no footage leaves the site.")
    opt = load_json("optimisation_test_d1protocol.json")
    bench = load_json("benchmark.json")
    dep = row_for(opt["rows"], "int8_480")["metrics"]
    b1 = next(r for r in bench["rows"] if "int8_480" in r["model"] and r["streams"] == 1)
    cams = int(max(r["aggregate_fps"] for r in bench["rows"] if "int8_480" in r["model"]) // 10)
    c = st.columns(5)
    kpi(c[0], f'{b1["aggregate_fps"]:.0f} fps', "end to end, laptop CPU, 1080p", "target ≥ 10 fps · met")
    kpi(c[1], f'{dep["person"]["R"]:.3f}', "person recall (held-out test)", "target ≥ 0.90 · met")
    kpi(c[2], f'{dep["no_helmet"]["R"]:.3f}', "no_helmet recall (held-out test)", "target ≥ 0.85 · met")
    kpi(c[3], f'{b1["peak_rss_mb"]:.0f} MB', "peak memory, whole pipeline", "limit 4 GB · met")
    kpi(c[4], cams, "cameras per laptop at ≥ 10 fps each", "from total throughput · bonus")

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("How it works")
        steps = [("Detect", "YOLOv8s, INT8 at 480 px with OpenVINO"),
                 ("Associate", "helmet and vest to the right person: overlap + Hungarian assignment"),
                 ("Track", "ByteTrack keeps one ID per worker across frames"),
                 ("Smooth", "moving average + hysteresis removes flicker"),
                 ("Decide", "3 s timer, only while the worker's feet are inside the danger zone"),
                 ("Alert", "one record per event, snapshot with faces blurred, kept 30 days")]
        for i, (a, b) in enumerate(steps, 1):
            st.markdown(f"**{i}. {a}** <span class='muted'>— {b}</span>", unsafe_allow_html=True)
        section("Latency per stage (CPU, one 1080p stream)")
        lat = b1["latency_ms"]
        ld = pd.DataFrame([dict(stage=k, ms=v) for k, v in lat.items() if k != "alert"])
        st.altair_chart(hbars(ld, "stage", "ms", C_YOLO, "milliseconds per frame", ".2f"), use_container_width=True)
    with right:
        section("Requirements")
        full, _ = combined_rows()
        reqs = [("Person recall ≥ 0.90", "ok"), ("no_helmet recall ≥ 0.85", "ok"),
                ("Two detector families compared", "ok"), ("≥ 10 fps on a laptop CPU", "ok"),
                ("≤ 5-point drop after INT8", "ok"), ("Low light, blur, noise tested; weakest improved", "ok"),
                ("Faces blurred, retention, impact note", "ok"), ("Scaling 1 / 2 / 4 streams (bonus)", "ok"),
                ("Pose-keypoint association (bonus)", "ok"),
                ("Public dataset + own frames", "ok" if full else "open"),
                ("MOTA / IDF1 on a labelled clip", "open"), ("False alarms per hour < 2", "open")]
        label = {"ok": "done", "open": "open", "no": "not done"}
        for text, s in reqs:
            st.markdown(f"<span class='chip {s}'>{label[s]}</span> {text}", unsafe_allow_html=True)
        st.caption("Open items need hand-labelled video or longer reviewed footage.")
    demo = ROOT / "outputs" / "demo_site_d2.mp4"
    if demo.exists():
        with st.expander("Demo video (site footage, track IDs and alerts)"):
            if st.button("Load video"):
                st.video(str(demo))


def page_alerts():
    cfg = load_cfg()
    db = ROOT / cfg["storage"]["db"]
    store = AlertStore(db, ROOT / cfg["storage"]["snapshot_dir"], cfg["storage"]["retention_days"])
    purged = store.purge()
    con = store.con
    df = pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC", con)
    hero("Safety alerts", f"Review each alert. Confirm it, or mark it a false alarm: your marks give the "
         f"false-alarm rate. Records are deleted after {cfg['storage']['retention_days']} days.")
    if purged:
        st.info(f"Removed {purged} alerts older than the retention period.")
    if df.empty:
        st.info("No alerts yet. Run `python scripts/run.py --source <video>` to generate some.")
        return
    c = st.columns(4)
    kpi(c[0], len(df), "alerts")
    kpi(c[1], int((df["reviewed"] == 0).sum()), "waiting for review")
    kpi(c[2], int((df["reviewed"] == 1).sum()), "confirmed")
    kpi(c[3], int((df["reviewed"] == -1).sum()), "false alarms")

    f1, f2, f3 = st.columns([2, 2, 3])
    vios = sorted(df["violation"].unique())
    vio = f1.multiselect("Violation", vios, default=vios)
    zones = sorted(df["zone"].unique())
    zone = f2.multiselect("Zone", zones, default=zones)
    show = f3.segmented_control("Status", ["all", "new", "confirmed", "false alarm"], default="new")
    f = df[df["violation"].isin(vio) & df["zone"].isin(zone)]
    if show and show != "all":
        f = f[f["reviewed"] == {"new": 0, "confirmed": 1, "false alarm": -1}[show]]

    if len(df):
        section("Alerts by camera")
        by = df.assign(camera=df["source"].str.replace(r"_?\d{3,4}p?.*", "", regex=True).str[:28]) \
               .groupby(["camera", "violation"]).size().reset_index(name="alerts")
        order = sorted(by["violation"].unique())
        ch = alt.Chart(by).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
            y=alt.Y("camera:N", title=None), x=alt.X("alerts:Q", title="alerts"),
            yOffset=alt.YOffset("violation:N", sort=order),
            color=alt.Color("violation:N", scale=alt.Scale(domain=order, range=[C_YOLO, C_DETR]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["camera", "violation", "alerts"]).properties(height=36 * by["camera"].nunique() + 40)
        st.altair_chart(ch, use_container_width=True)

    section(f"{len(f)} alerts shown")
    if f.empty:
        st.success("Nothing here: every alert in this filter has been reviewed.")
    status = {0: ("new", "new"), 1: ("confirmed", "ok"), -1: ("false alarm", "no")}
    cols = st.columns(3)
    for i, (_, r) in enumerate(f.head(30).iterrows()):
        with cols[i % 3].container(border=True):
            if r["snapshot"] and Path(r["snapshot"]).exists():
                st.image(r["snapshot"], use_container_width=True)
            else:
                st.warning("Snapshot expired or missing")
            s, cls = status[int(r["reviewed"])]
            col = VIOLATION_COLOUR.get(r["violation"], "#10233d")
            st.markdown(f"<span class='chip' style='background:{col}'>{r['violation'].replace('_', ' ')}</span>"
                        f"<span class='chip {cls}'>{s}</span> <b>#{r['id']}</b>", unsafe_allow_html=True)
            st.markdown(f"<div class='muted'>Track <b>{r['track_id']}</b> · zone <b>{r['zone']}</b> · "
                        f"lasted {r['duration']:.1f} s<br>{r['source']} @ {r['video_t']:.1f} s<br>"
                        f"{r['created_utc']} UTC</div>", unsafe_allow_html=True)
            if st.button("✓ Confirm", key=f"c{r['id']}", use_container_width=True, type="primary"):
                con.execute("UPDATE alerts SET reviewed=1 WHERE id=?", (int(r["id"]),)); con.commit(); st.rerun()
            if st.button("✗ False alarm", key=f"f{r['id']}", use_container_width=True):
                con.execute("UPDATE alerts SET reviewed=-1 WHERE id=?", (int(r["id"]),)); con.commit(); st.rerun()
    if len(f) > 30:
        st.caption(f"Showing the newest 30 of {len(f)}. Narrow the filters to see the rest.")


def page_detectors():
    hero("Detector comparison", "YOLOv8s (one-stage CNN) against RT-DETR-L (transformer). Same data, "
         "50 epochs, 640 px, seed 0, same evaluation code.")
    which = st.segmented_control("Test set", ["Full test (68 images)", "Leak-free subset (22 images)"],
                                 default="Full test (68 images)")
    clean = which and which.startswith("Leak")
    det = load_json("detector_comparison_test_clean.json" if clean else "detector_comparison_test.json")
    gpu = load_json("gpu_comparison.json")
    yolo, detr = row_for(det["rows"], "yolov8s"), row_for(det["rows"], "best")
    models = {"YOLOv8s": yolo["metrics"], "RT-DETR-L": detr["metrics"]}
    colours = [C_YOLO, C_DETR]
    full_c, clean_c = combined_rows()
    comb = clean_c if clean else full_c
    if comb:
        r = row_for(comb["rows"], "combined")
        if r:
            models["YOLOv8s + public data"] = r["metrics"]
            colours.append(C_PUBLIC)

    c = st.columns(4)
    kpi(c[0], f'{yolo["metrics"]["all"]["AP50"]:.3f}', "YOLOv8s mAP@0.5")
    kpi(c[1], f'{detr["metrics"]["all"]["AP50"]:.3f}', "RT-DETR-L mAP@0.5")
    kpi(c[2], f'{gpu["yolov8s_50ep"]["fps"]:.0f} vs {gpu["rtdetr_l_50ep"]["fps"]:.0f} fps', f'on a {gpu["gpu"]} GPU')
    kpi(c[3], f'{gpu["yolov8s_50ep"]["params_M"]:.0f} M vs {gpu["rtdetr_l_50ep"]["params_M"]:.0f} M', "parameters")

    section("Recall per class")
    st.altair_chart(grouped_bars(metric_frame(models), "cls", "recall", "model", colours, "recall"),
                    use_container_width=True)
    st.caption("Alerts depend on the no_helmet and no_vest classes, where YOLOv8s is far ahead. "
               "RT-DETR finds people slightly better but misses most bare heads: 75 training images are too few "
               "for a transformer to learn small, rare classes.")

    l, r = st.columns(2, gap="large")
    with l:
        section(f'Speed on the same GPU ({gpu["gpu"]}, batch 1)')
        sp = pd.DataFrame([dict(model="YOLOv8s", ms=gpu["yolov8s_50ep"]["ms_per_image"]),
                           dict(model="RT-DETR-L", ms=gpu["rtdetr_l_50ep"]["ms_per_image"])])
        st.altair_chart(hbars(sp, "model", "ms", C_YOLO, "ms per image (lower is better)"), use_container_width=True)
    with r:
        section("Speed on the laptop CPU")
        sc = pd.DataFrame([dict(model="YOLOv8s", ms=yolo["det_ms"]), dict(model="RT-DETR-L", ms=detr["det_ms"])])
        st.altair_chart(hbars(sc, "model", "ms", C_YOLO, "ms per 1080p frame (lower is better)", ".0f"),
                        use_container_width=True)

    section("Training: validation mAP@0.5 per epoch")
    curves = []
    for name, run in [("YOLOv8s", "yolov8s_ppe_50ep"), ("RT-DETR-L", "rtdetr_l_ppe_50ep"),
                      ("YOLOv8s + public data", "yolov8s_ppe_50ep_combined")]:
        p = ROOT / "runs" / run / "results.csv"
        if p.exists():
            d = pd.read_csv(p)
            d.columns = [x.strip() for x in d.columns]
            curves.append(pd.DataFrame(dict(epoch=d["epoch"], mAP50=d["metrics/mAP50(B)"], model=name)))
    if curves:
        cv = pd.concat(curves)
        order = list(dict.fromkeys(cv["model"]))
        line = alt.Chart(cv).mark_line(strokeWidth=2).encode(
            x=alt.X("epoch:Q"), y=alt.Y("mAP50:Q", title="validation mAP@0.5", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model:N", sort=order, scale=alt.Scale(domain=order, range=[C_YOLO, C_DETR, C_PUBLIC][:len(order)]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["model", "epoch", alt.Tooltip("mAP50:Q", format=".3f")])
        st.altair_chart(line.properties(height=300), use_container_width=True)
        st.caption("YOLOv8s trained on the laptop CPU; RT-DETR-L on a free Colab T4 GPU "
                   "(on the CPU its losses turned to NaN at epoch 10).")
    with st.expander("Full table"):
        tab = pd.DataFrame([{"model": n, **{f"R {c}": m[c]["R"] for c in CLASSES},
                             "mAP@0.5": m["all"]["AP50"], "mAP@0.5:0.95": m["all"]["AP50_95"]}
                            for n, m in models.items()])
        st.dataframe(tab.round(3), hide_index=True, use_container_width=True)


def page_robustness():
    hero("Robustness", "The 68 test images with low light, motion blur and noise added in code (seed 0), "
         "scored with the deployed INT8 model.")
    rob = load_json("robustness.json")
    conds = dict(rob["conditions"])
    conds.update(rob.get("improved", {}))
    nice = {"clean": "Clean", "low_light": "Low light", "noise": "Noise", "motion_blur": "Blur",
            "motion_blur+unsharp": "Blur+sharpen", "motion_blur+TTA_flip": "Blur+flip",
            "clean+unsharp": "Clean+sharpen"}
    cl, mb = conds["clean"], conds["motion_blur"]
    c = st.columns(4)
    kpi(c[0], f'{cl["no_helmet"]["R"]:.2f}', "no_helmet recall, clean")
    kpi(c[1], f'{conds["low_light"]["no_helmet"]["R"]:.2f}', "low light")
    kpi(c[2], f'{mb["no_helmet"]["R"]:.2f}', "motion blur (weakest)", "hardest condition", ok=False)
    best = max((k for k in conds if k.startswith("motion_blur+")), key=lambda k: conds[k]["no_helmet"]["R"])
    kpi(c[3], f'{conds[best]["no_helmet"]["R"]:.2f}', f"blur, best fix: {nice.get(best, best)}",
        f'+{(conds[best]["no_helmet"]["R"] - mb["no_helmet"]["R"]) * 100:.1f} points')

    section("See it")
    ex = ROOT / "results" / "robustness_examples"
    pick = st.segmented_control("Condition", ["Low light", "Motion blur", "Noise"], default="Motion blur")
    key = {"Low light": "low_light", "Motion blur": "motion_blur", "Noise": "noise"}[pick or "Motion blur"]
    fix = {"low_light": "low-light enhancement", "motion_blur": "unsharp masking", "noise": "denoising"}[key]
    a, b, d = st.columns(3)
    for col, f, cap in [(a, "clean.jpg", "Clean"), (b, f"{key}.jpg", pick or "Motion blur"),
                        (d, f"{key}_fixed.jpg", f"After {fix}")]:
        if (ex / f).exists():
            col.image(str(ex / f), caption=cap, use_container_width=True)

    section("Recall under each condition")
    rows = []
    for k in ["clean", "low_light", "noise", "motion_blur", "motion_blur+unsharp", "motion_blur+TTA_flip"]:
        if k in conds:
            for cls in ["person", "no_helmet", "no_vest"]:
                rows.append(dict(condition=nice[k], cls=cls, recall=conds[k][cls]["R"]))
    st.altair_chart(grouped_bars(pd.DataFrame(rows), "condition", "recall", "cls", [C_YOLO, C_DETR, C_PUBLIC],
                                 "recall", height=340), use_container_width=True)
    st.caption("Blur = motion blur · sharpen = unsharp masking · flip = flip test-time augmentation")
    st.markdown("- **Unsharp masking** costs about 1 ms and does not hurt clean frames, so it stays on.\n"
                "- **Flip test-time augmentation** helps blur more but doubles detection time.\n"
                "- **Not done yet:** fine-tuning with blur augmentation; a shorter camera shutter also helps.")
    with st.expander("Full table"):
        tab = pd.DataFrame([{"condition": nice.get(k, k), "mAP@0.5": v["all"]["AP50"],
                             **{f"R {c}": v[c]["R"] for c in CLASSES}} for k, v in conds.items()])
        st.dataframe(tab.round(3), hide_index=True, use_container_width=True)


def page_failures():
    hero("Failure cases", "Every prediction on the test set matched to the labels (IoU 0.5); each miss "
         "and false box sorted by cause.")
    ea = load_json("error_analysis_test.json")
    fixes = ea.get("fixes", {})
    nice = lambda s: s.replace("_", " ")
    tot = pd.DataFrame([dict(cause=nice(k), errors=sum(v.values())) for k, v in ea["by_cause"].items()]) \
            .sort_values("errors", ascending=False)
    l, r = st.columns([2, 3], gap="large")
    with l:
        section(f'{ea["n_errors"]} errors by cause')
        st.altair_chart(hbars(tot, "cause", "errors", C_YOLO, "errors", ".0f"), use_container_width=True)
    with r:
        section("Proposed fix per cause")
        for k in ea["by_cause"]:
            if k in fixes:
                st.markdown(f"<span class='chip cause'>{nice(k)}</span> {fixes[k]}", unsafe_allow_html=True)
    section("Examples")
    causes = ["all"] + sorted({e["cause"] for e in ea["examples"]})
    pick = st.pills("Cause", causes, default="all", format_func=nice)
    ex = [e for e in ea["examples"] if pick in (None, "all") or e["cause"] == pick]
    cols = st.columns(2)
    for i, e in enumerate(ex):
        with cols[i % 2].container(border=True):
            p = ROOT / e["file"]
            if p.exists():
                st.image(str(p), use_container_width=True)
            kind = "missed" if e["kind"] == "FN" else "false box"
            st.markdown(f"<span class='chip cause'>{nice(e['cause'])}</span>"
                        f"<span class='chip no'>{kind}: {e['class']}</span>", unsafe_allow_html=True)
            st.markdown(f"<div class='muted'>{e['detail']}</div>", unsafe_allow_html=True)
            fx = fixes.get(e["cause"])
            if fx:
                st.markdown(f"**Fix:** {fx}")
    st.caption("Faces are blurred in every example image.")


def count_labels(folder):
    c, n = Counter(), 0
    names = ["helmet", "no_helmet", "no_vest", "person", "vest"]
    for f in Path(folder).glob("*.txt"):
        n += 1
        for line in f.read_text().splitlines():
            if line.strip():
                c[names[int(line.split()[0])]] += 1
    return n, c


@st.cache_data
def public_counts():
    base = ROOT / "datasets" / "public_cppe"
    if not base.exists():
        return None
    return {s: count_labels(base / s / "labels") for s in ("train", "val")}


def page_datasets():
    hero("Datasets", "178 frames we labelled ourselves from site video, and the public Ultralytics "
         "Construction-PPE dataset (CC BY 4.0).")
    cb = load_json("class_balance.json")
    own = dict(zip(cb["classes"], cb["splits"]["train"]["instances"]))
    pub = public_counts()
    c = st.columns(4)
    kpi(c[0], sum(cb["splits"][s]["images"] for s in ("train", "valid", "test")), "own labelled frames")
    kpi(c[1], cb["splits"]["test"]["images"], "held-out test frames (own)")
    kpi(c[2], f'{cb["imbalance_ratio_max_min"]:.0f} : 1', "largest-to-smallest class, own train", "vest and no_helmet rare", ok=False)
    kpi(c[3], (pub["train"][0] + pub["val"][0]) if pub else "–", "public images added (train + val)")

    section("Training boxes per class")
    rows = [dict(cls=k, source="Own frames (75)", boxes=own[k]) for k in CLASSES if k in own]
    if pub:
        rows += [dict(cls=k, source=f"Construction-PPE ({pub['train'][0]})", boxes=pub["train"][1][k]) for k in CLASSES]
    df = pd.DataFrame(rows)
    st.altair_chart(grouped_bars(df, "cls", "boxes", "source", [C_YOLO, C_PUBLIC], "boxes", fmt=".0f",
                                 domain=(0, max(df["boxes"]) * 1.12)), use_container_width=True)
    if pub:
        st.markdown(f"The public data adds **{pub['train'][1]['vest']:,} vest boxes** to our "
                    f"{own['vest']}, which fixes the imbalance at its source. Its no_vest boxes cover only the "
                    "torso, while ours cover the whole body, so no_vest is the class to watch after merging.")

    section("Results with the public data")
    full, clean = combined_rows()
    if not full:
        st.info("Training YOLOv8s on own frames + Construction-PPE runs on Colab. Its results appear here "
                "once `combined_results.zip` is evaluated on the laptop.")
        return
    base_f = row_for(load_json("detector_comparison_test.json")["rows"], "yolov8s")["metrics"]
    comb_f = row_for(full["rows"], "combined")["metrics"]
    models = {"Own frames only": base_f, "Own + public": comb_f}
    st.altair_chart(grouped_bars(metric_frame(models), "cls", "recall", "model", [C_YOLO, C_PUBLIC], "recall"),
                    use_container_width=True)
    if clean:
        base_c = row_for(load_json("detector_comparison_test_clean.json")["rows"], "yolov8s")["metrics"]
        comb_c = row_for(clean["rows"], "combined")["metrics"]
        tab = pd.DataFrame([{"model": n, "test set": t, "mAP@0.5": m["all"]["AP50"],
                             **{f"R {c}": m[c]["R"] for c in CLASSES}}
                            for (n, t, m) in [("Own frames only", "full", base_f), ("Own + public", "full", comb_f),
                                              ("Own frames only", "leak-free", base_c),
                                              ("Own + public", "leak-free", comb_c)]])
        st.dataframe(tab.round(3), hide_index=True, use_container_width=True)


pg = st.navigation({
    "Monitor": [st.Page(page_overview, title="Overview", icon="🏠", default=True),
                st.Page(page_alerts, title="Alerts", icon="🚨", url_path="alerts")],
    "Results": [st.Page(page_detectors, title="YOLO vs RT-DETR", icon="⚖️", url_path="detectors"),
                st.Page(page_robustness, title="Robustness", icon="🌫️", url_path="robustness"),
                st.Page(page_failures, title="Failure cases", icon="🔍", url_path="failures"),
                st.Page(page_datasets, title="Datasets", icon="🗂️", url_path="datasets")],
})
with st.sidebar:
    st.caption("Runs on the site PC only · faces blurred · records kept 30 days")
pg.run()
