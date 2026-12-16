import hashlib
import io
import json
import os
from collections import Counter
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# =========================================================
# MILESTONE 2 - SAFETY INTELLIGENCE & WORKER PROTECTION
# PPE detection - worker monitoring - safety agent - analytics
# =========================================================

st.set_page_config(page_title="Safety Intelligence Dashboard", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

MODEL_REPO = "iaac-maai/day4-example-ppe-detector"
MODEL_FILE = "model.pt"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_FILE = os.path.join(BASE_DIR, "milestone2_safety_history.csv")
INCIDENT_FILE = os.path.join(BASE_DIR, "milestone2_incident_log.csv")

COLORS = {"person": "#3b82f6", "helmet": "#16a34a", "vest": "#0d9488",
          "missing_helmet": "#dc2626", "missing_vest": "#f97316"}
NAMES = {"person": "Person", "helmet": "Hard hat", "missing_helmet": "Missing hard hat",
         "vest": "Safety vest", "missing_vest": "Missing vest"}
COUNT_COLS = ["People Detected", "Hard Hats", "Missing Hard Hats", "Safety Vests",
              "Missing Vests", "PPE Violations", "Workers Compliant"]
PCT_COLS = ["PPE Item Compliance (%)", "Safety Score (illustrative)"]

st.markdown("""
<style>
 .stApp { background:#f4f7fb; }
 .block-container { padding-top:1.2rem; padding-bottom:2.5rem; }
 [data-testid="stSidebar"] { background:#14243a; }
 [data-testid="stSidebar"] * { color:#edf4ff; }
 .hero { background:linear-gradient(115deg,#14243a,#1d4268); padding:22px 28px; border-radius:16px;
         color:white; margin-bottom:16px; display:flex; justify-content:space-between; align-items:center; }
 .hero h1 { margin:0; font-size:27px; color:white; }
 .hero p { margin:6px 0 0; color:#d6e5f7; font-size:14px; }
 .pill { background:#e8efff; color:#2547a8; padding:6px 13px; border-radius:20px; font-size:12px; font-weight:600; }
 .sec { color:#172b45; font-size:18px; font-weight:700; margin:10px 0 10px; }
 .panel { background:white; border:1px solid #e5eaf1; border-radius:12px; padding:15px 18px; margin-bottom:12px; }
 .chip { display:inline-block; background:#f2f6fc; color:#31445f; border:1px solid #e6edf6;
         padding:6px 10px; border-radius:8px; font-size:12px; margin:3px 5px 3px 0; }
 .chip-off { opacity:.55; border-style:dashed; }
 .kpi { background:white; border:1px solid #e5eaf1; border-radius:12px; padding:14px 16px; min-height:100px; }
 .kpi-label { color:#64748b; font-size:12px; font-weight:600; }
 .kpi-value { color:#172b45; font-size:30px; font-weight:800; margin-top:6px; }
 .kpi-green { background:#ecfbf1; border-left:4px solid #16a34a; }
 .kpi-orange { background:#fff4e8; border-left:4px solid #f97316; }
 .kpi-blue { background:#eaf1ff; border-left:4px solid #2563eb; }
 .kpi-grey { background:#f1f5f9; border-left:4px solid #64748b; }
 .bar-row { margin:11px 0; }
 .bar-head { display:flex; justify-content:space-between; font-size:13px; color:#31445f; }
 .bar-track { background:#e8edf3; border-radius:6px; height:8px; margin-top:4px; }
 .bar-fill { height:8px; border-radius:6px; }
 .sev { display:inline-block; padding:6px 14px; border-radius:8px; font-weight:700; color:white; }
 .sev-High { background:#dc2626; } .sev-Medium { background:#f97316; }
 .sev-Low { background:#16a34a; } .sev-Unknown { background:#64748b; }
</style>
""", unsafe_allow_html=True)


# ------------------------- Model & detection ---------------------

@st.cache_resource
def load_model():
    return YOLO(hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE))


def identify_class(name):
    n = str(name).lower().replace("_", "").replace("-", "").replace(" ", "")
    if n in {"person", "worker"}: return "person"
    if n in {"hardhat", "helmet"}: return "helmet"
    if n in {"nohardhat", "nohelmet"}: return "missing_helmet"
    if n in {"safetyvest", "vest"}: return "vest"
    if n in {"nosafetyvest", "novest"}: return "missing_vest"
    return "other"


@st.cache_data(show_spinner=False)
def run_detection(data, conf):
    """Cached so moving filters/tabs does not re-run the model."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    model = load_model()
    r = model.predict(image, conf=conf, verbose=False)[0]
    dets = []
    for b in r.boxes:
        name = model.names[int(b.cls[0].item())]
        dets.append({"group": identify_class(name), "class": name,
                     "conf": float(b.conf[0].item()),
                     "box": [float(v) for v in b.xyxy[0].tolist()]})
    return dets, image.size


def center(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
def inside(p, b): return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]
def pct(a, b): return a / b * 100 if b else None
def fmt(p): return "N/A" if p is None else f"{p:.1f}%"


def match_workers(dets):
    """Link each PPE box to the person box that contains its center."""
    people = sorted([d for d in dets if d["group"] == "person"], key=lambda d: d["box"][0])
    workers = []
    for i, p in enumerate(people, 1):
        w = {"Worker": f"Worker {i}", "helmet": "Unknown", "vest": "Unknown", "box": p["box"]}
        best = {}
        for d in dets:
            g = d["group"]
            if g in ("helmet", "missing_helmet", "vest", "missing_vest") and inside(center(d["box"]), p["box"]):
                kind = "helmet" if "helmet" in g else "vest"
                if kind not in best or d["conf"] > best[kind]["conf"]:
                    best[kind] = d
        for kind, d in best.items():
            w[kind] = "OK" if d["group"] == kind else "Missing"
        workers.append(w)
    return workers


def wstatus(w):
    if "Missing" in (w["helmet"], w["vest"]): return "🔴 Violation"
    if w["helmet"] == w["vest"] == "OK": return "✅ Compliant"
    return "⚪ Unverified"


def summarize(dets):
    c = Counter(d["group"] for d in dets)
    oh, ov = c["helmet"] + c["missing_helmet"], c["vest"] + c["missing_vest"]
    viol = c["missing_helmet"] + c["missing_vest"]
    return {"counts": c, "violations": viol, "helmet": pct(c["helmet"], oh), "vest": pct(c["vest"], ov),
            "compliance": pct(c["helmet"] + c["vest"], oh + ov),
            "score": max(0, 100 - viol * 8) if (oh + ov) else None}


def build_alerts(dets, workers):
    out = []
    for d in dets:
        if d["group"] in ("missing_helmet", "missing_vest"):
            who = next((w["Worker"] for w in workers if inside(center(d["box"]), w["box"])), "Unassigned")
            helmet = d["group"] == "missing_helmet"
            out.append({"Worker": who, "Alert": "Possible missing hard hat" if helmet else "Possible missing safety vest",
                        "Severity": "High" if helmet else "Medium", "Confidence (%)": round(d["conf"] * 100, 1),
                        "Status": "Open", "Note": ""})
    return out


def violation_points(dets, size):
    pts = []
    for d in dets:
        if d["group"] in ("missing_helmet", "missing_vest"):
            cx, cy = center(d["box"])
            kind = "Hard hat" if d["group"] == "missing_helmet" else "Vest"
            pts.append([round(cx / size[0], 4), round(cy / size[1], 4), kind])
    return pts

def draw(img, dets, show):
    out = img.copy()
    d = ImageDraw.Draw(out)
    lw, size = max(2, out.width // 300), max(12, out.width // 55)
    try: font = ImageFont.load_default(size=size)
    except TypeError: font = ImageFont.load_default()
    for x in dets:
        if x["group"] not in show: continue
        col = COLORS.get(x["group"], "#888888")
        x1, y1, x2, y2 = x["box"]
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        label = f'{x["class"]} {x["conf"]:.0%}'
        tb = d.textbbox((x1, y1), label, font=font)
        d.rectangle([tb[0], tb[1] - 2, tb[2] + 4, tb[3] + 2], fill=col)
        d.text((x1 + 2, y1), label, fill="white", font=font)
    return out


# ------------------------- Safety agent --------------------------

class SafetyAgent:
    """Rule-based agent: assesses severity, spots trends, recommends prioritised actions."""

    def __init__(self, history):
        self.h = clean(history) if not history.empty else history

    def assess(self, s, workers):
        c = s["counts"]
        bad = [w for w in workers if "Missing" in (w["helmet"], w["vest"])]
        if not c["person"] and not s["violations"]: level = "Unknown"
        elif c["missing_helmet"] or s["violations"] >= 3: level = "High"
        elif s["violations"]: level = "Medium"
        else: level = "Low"
        findings = [f"{c['person']} worker(s) detected; {len(bad)} with a possible PPE violation.",
                    f"Hard-hat compliance {fmt(s['helmet'])}, vest compliance {fmt(s['vest'])}."]
        actions = []
        if level == "High": actions.append("Notify the site supervisor now and brief the crew on PPE rules.")
        if c["missing_helmet"]: actions.append("Verify hard-hat alerts on the image; workers must wear approved helmets before continuing.")
        if c["missing_vest"]: actions.append("Verify vest alerts and enforce high-visibility clothing in the work area.")
        if not s["violations"]: actions.append("No violations detected. Continue routine inspections.")
        actions.append("Record confirmed incidents and follow the site safety procedure.")
        return level, findings, actions

    def trend(self):
        if self.h.empty or len(self.h) < 4:
            return "Not enough history for a trend yet (4+ inspections needed)."
        comp = self.h["PPE Item Compliance (%)"].dropna()
        if len(comp) < 4: return "Not enough compliance data for a trend yet."
        recent, prior = comp.tail(3).mean(), comp.iloc[:-3].tail(3).mean()
        if recent - prior <= -5: return f"⚠️ Compliance is declining: {recent:.0f}% recently vs {prior:.0f}% before."
        if recent - prior >= 5: return f"✅ Compliance is improving: {recent:.0f}% recently vs {prior:.0f}% before."
        return f"Compliance is stable at about {recent:.0f}%."


# ------------------------- History helpers -----------------------

def read_csv_safe(path):
    if not os.path.exists(path): return pd.DataFrame()
    try: return pd.read_csv(path)
    except Exception:
        try: return pd.read_csv(path, on_bad_lines="skip")
        except Exception: return pd.DataFrame()


def read_history(): return read_csv_safe(HISTORY_FILE)


def clean(df):
    df = df.copy()
    for c in COUNT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0) if c in df.columns else 0
    for c in PCT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else float("nan")
    return df


def save_history(row, key):
    saved = st.session_state.setdefault("saved_keys", set())
    if key in saved: return
    pd.concat([read_history(), pd.DataFrame([row])], ignore_index=True).to_csv(HISTORY_FILE, index=False)
    saved.add(key)


def site_stats(h):
    if h.empty: return {"compliance": None, "helmet": None, "vest": None, "violations": 0, "people": 0, "score": None, "n": 0}
    h = clean(h)
    hh, mh, v, mv = h["Hard Hats"].sum(), h["Missing Hard Hats"].sum(), h["Safety Vests"].sum(), h["Missing Vests"].sum()
    score = h["Safety Score (illustrative)"].mean()
    return {"compliance": pct(hh + v, hh + mh + v + mv), "helmet": pct(hh, hh + mh), "vest": pct(v, v + mv),
            "violations": int(mh + mv), "people": int(h["People Detected"].sum()),
            "score": None if pd.isna(score) else score, "n": len(h)}


# ------------------------- UI helpers ----------------------------

def kpi(label, value, css, icon):
    st.markdown(f'<div class="kpi kpi-{css}"><div class="kpi-label">{icon} &nbsp; {label}</div>'
                f'<div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)


def bar(label, p, color, note=None):
    txt = note or fmt(p).replace(".0%", "%")
    w = 0 if p is None else p
    return (f'<div class="bar-row"><div class="bar-head"><span>{label}</span><b>{txt}</b></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{w}%;background:{color}"></div></div></div>')


def donut(p, key):
    v = p or 0
    col = "#16a34a" if v >= 90 else "#f59e0b" if v >= 70 else "#dc2626"
    fig = go.Figure(go.Pie(values=[v, 100 - v], hole=.74, sort=False, textinfo="none", hoverinfo="skip",
                           marker_colors=[col, "#e5eaf1"]))
    fig.update_layout(height=210, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                      annotations=[dict(text="N/A" if p is None else f"{v:.0f}%", x=.5, y=.5, showarrow=False, font_size=30)])
    st.plotly_chart(fig, use_container_width=True, key=key)


def violation_map(img, L):
    w, h = L["size"]
    pts = violation_points(L["dets"], L["size"])
    fig = px.imshow(img)
    if pts:
        fig.add_trace(go.Scatter(x=[p[0] * w for p in pts], y=[p[1] * h for p in pts], mode="markers",
                                 marker=dict(size=24, color="rgba(220,38,38,.55)", line=dict(color="white", width=2)),
                                 text=[f"Missing {p[2].lower()}" for p in pts], hoverinfo="text"))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      xaxis_visible=False, yaxis_visible=False)
    st.plotly_chart(fig, use_container_width=True, key="vmap")
    if not pts: st.caption("No violation locations on this image.")


# ------------------------- Input / analysis ----------------------

def input_section(confidence):
    st.markdown('<div class="sec">Construction Site Image Analysis</div>', unsafe_allow_html=True)
    mode = st.radio("Image source", ["Upload image", "Use camera"], horizontal=True)
    f = (st.file_uploader("Upload a construction-site image", type=["jpg", "jpeg", "png"], key="upload")
         if mode == "Upload image" else st.camera_input("Take a photo", key="cam"))
    if f is None: return
    data = f.getvalue()
    key = f"{hashlib.md5(data).hexdigest()}_{confidence:.2f}"
    if st.session_state.get("latest", {}).get("key") == key: return
    try:
        with st.spinner("Loading model and analysing the image..."):
            dets, size = run_detection(data, confidence)
    except Exception as error:
        st.error("The model could not analyse this image. Check your internet connection and installed packages.")
        st.exception(error)
        return
    workers, s = match_workers(dets), summarize(dets)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    name = getattr(f, "name", "camera.jpg")
    st.session_state.latest = {"key": key, "name": name, "data": data, "size": size, "dets": dets, "workers": workers,
                               "summary": s, "alerts": build_alerts(dets, workers), "time": now}
    c = s["counts"]
    save_history({"Date and Time": now, "Image": name, "People Detected": c["person"], "Hard Hats": c["helmet"],
                  "Missing Hard Hats": c["missing_helmet"], "Safety Vests": c["vest"], "Missing Vests": c["missing_vest"],
                  "PPE Item Compliance (%)": None if s["compliance"] is None else round(s["compliance"], 1),
                  "PPE Violations": s["violations"], "Safety Score (illustrative)": s["score"],
                  "Workers Compliant": sum(wstatus(w).startswith("✅") for w in workers),
                  "Violation Points": json.dumps(violation_points(dets, size))}, key)


# ------------------------- Sidebar -------------------------------

with st.sidebar:
    st.markdown("## 🛡️ Safety Intelligence")
    st.caption("Milestone 2 · Worker Protection")
    st.divider()
    page = st.radio("NAVIGATION", ["Dashboard", "PPE Detection", "Worker Monitoring",
                                   "Safety Agent & Alerts", "Analytics", "History"])
    st.divider()
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.25, 0.05)
    st.caption("Lower confidence shows more detections, including false positives.")
    st.divider()
    st.caption("Model: YOLO PPE detector (Hugging Face)")
    st.caption("Prototype: verify alerts with a site supervisor.")

st.markdown("""
<div class="hero"><div><h1>🛡️ Safety Intelligence Dashboard</h1>
<p>AI-assisted PPE compliance, worker monitoring and site safety insights</p></div>
<span class="pill">● Image inspection mode</span></div>
""", unsafe_allow_html=True)

L = st.session_state.get("latest")

# ------------------------- Dashboard -----------------------------

if page == "Dashboard":
    on = ["PPE Compliance Monitoring", "Worker Safety Analytics", "Safety Incident Tracking",
          "Violation Trend Analytics", "Violation Heatmap", "Safety Recommendations"]
    off = ["Worker Attendance", "Unsafe Behavior Detection", "Safety Zone Violations", "Boots & Gloves Detection"]
    st.markdown('<div class="sec">Safety Intelligence Features</div><div class="panel">'
                + "".join(f'<span class="chip">✓ {x}</span>' for x in on)
                + "".join(f'<span class="chip chip-off">○ {x} (planned)</span>' for x in off)
                + "</div>", unsafe_allow_html=True)
    input_section(confidence)
    L = st.session_state.get("latest")
    site = site_stats(read_history())

    st.markdown('<div class="sec">Key Performance Indicators (all inspections)</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi("PPE Compliance Rate", fmt(site["compliance"]), "green", "🟢")
    with k2: kpi("Safety Violations", site["violations"], "orange", "⚠️")
    with k3: kpi("Workers Monitored", site["people"], "blue", "👷")
    with k4: kpi("Avg Safety Score", "N/A" if site["score"] is None else f"{site['score']:.0f}/100", "grey", "★")

    left, right = st.columns([1.2, .8], gap="large")
    with left:
        st.markdown('<div class="sec">Live Inspection</div>', unsafe_allow_html=True)
        if L:
            show = st.multiselect("Show on image", list(NAMES), default=list(NAMES), format_func=NAMES.get)
            img = Image.open(io.BytesIO(L["data"])).convert("RGB")
            t1, t2, t3 = st.tabs(["Annotated", "Original", "Violation map"])
            with t1: st.image(draw(img, L["dets"], show), use_container_width=True)
            with t2: st.image(img, use_container_width=True)
            with t3: violation_map(img, L)
        else:
            st.markdown('<div class="panel"><b>📷 Start a safety inspection</b><br><span style="color:#64748b;font-size:13px">'
                        'Upload a JPG/PNG or use the camera. The model detects people, hard hats, vests and missing PPE.</span></div>',
                        unsafe_allow_html=True)
    with right:
        st.markdown('<div class="sec">Safety Compliance by PPE Type</div>', unsafe_allow_html=True)
        scope = st.radio("Scope", ["Current image", "All inspections"], horizontal=True,
                         index=0 if L else 1, label_visibility="collapsed")
        st_ = L["summary"] if (L and scope == "Current image") else site
        donut(st_["compliance"], "donut")
        st.markdown('<div class="panel">'
                    + bar("Hard Hats", st_["helmet"], "#16a34a") + bar("Safety Vests", st_["vest"], "#2563eb")
                    + bar("Safety Boots", None, "#cbd5e1", "Not supported by model")
                    + bar("Protective Gloves", None, "#cbd5e1", "Not supported by model") + "</div>",
                    unsafe_allow_html=True)
    st.caption("Compliance is item-level (PPE boxes), not verified per worker. See Worker Monitoring for worker-level status.")

# ------------------------- PPE Detection -------------------------

elif page == "PPE Detection":
    input_section(confidence)
    L = st.session_state.get("latest")
    if L:
        img = Image.open(io.BytesIO(L["data"])).convert("RGB")
        a, b = st.columns(2)
        with a:
            st.subheader("Uploaded image"); st.image(img, use_container_width=True)
        with b:
            st.subheader("Annotated detection")
            show = st.multiselect("Show classes", list(NAMES), default=list(NAMES), format_func=NAMES.get)
            st.image(draw(img, L["dets"], show), use_container_width=True)
        df = pd.DataFrame([{"Detected Class": d["class"], "Category": NAMES.get(d["group"], "Other"),
                            "Confidence (%)": round(d["conf"] * 100, 1)} for d in L["dets"]])
        if df.empty:
            st.info("No objects detected above the selected confidence threshold.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(px.bar(df["Category"].value_counts().reset_index(), x="Category", y="count",
                                       title="Detections by category", color="Category"), use_container_width=True)
            with c2:
                st.plotly_chart(px.box(df, x="Category", y="Confidence (%)", points="all",
                                       title="Confidence by category"), use_container_width=True)
            st.dataframe(df, use_container_width=True, hide_index=True)

# ------------------------- Worker Monitoring ---------------------

elif page == "Worker Monitoring":
    st.markdown('<div class="sec">Worker Safety Monitoring</div>', unsafe_allow_html=True)
    if not L:
        st.info("Analyse an image on the Dashboard first.")
    elif not L["workers"]:
        st.info("No workers were detected in the latest image.")
    else:
        ws = L["workers"]
        rows = [{"Worker": w["Worker"], "Hard hat": w["helmet"], "Vest": w["vest"], "Status": wstatus(w)} for w in ws]
        df = pd.DataFrame(rows)
        ok = int((df["Status"] == "✅ Compliant").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Workers detected", len(ws)); m2.metric("Fully compliant", ok)
        m3.metric("Worker-level compliance", fmt(pct(ok, len(ws))))
        a, b = st.columns([1.2, .8])
        with a: st.dataframe(df, use_container_width=True, hide_index=True)
        with b:
            st.plotly_chart(px.pie(df, names="Status", hole=.55, title="Workers by status",
                                   color="Status", color_discrete_map={"✅ Compliant": "#16a34a", "🔴 Violation": "#dc2626", "⚪ Unverified": "#94a3b8"}),
                            use_container_width=True)
        pick = st.selectbox("Inspect a worker", [w["Worker"] for w in ws])
        w = next(x for x in ws if x["Worker"] == pick)
        img = Image.open(io.BytesIO(L["data"])).convert("RGB")
        c1, c2 = st.columns([1, 1])
        with c1: st.image(img.crop(tuple(int(v) for v in w["box"])), caption=pick, use_container_width=True)
        with c2:
            st.write(f"**Status:** {wstatus(w)}")
            st.write(f"🪖 Hard hat: **{w['helmet']}**")
            st.write(f"🦺 Safety vest: **{w['vest']}**")
            st.caption("PPE is linked to a worker when the PPE box centre falls inside the person box. 'Unknown' means no PPE detection for that item.")

# ------------------------- Safety Agent & Alerts -----------------

elif page == "Safety Agent & Alerts":
    st.markdown('<div class="sec">Safety Agent & Alerts</div>', unsafe_allow_html=True)
    agent = SafetyAgent(read_history())
    st.markdown("**Trend analysis**")
    st.info(agent.trend())
    if not L:
        st.info("Analyse an image on the Dashboard to get a severity assessment and alerts.")
    else:
        level, findings, actions = agent.assess(L["summary"], L["workers"])
        st.caption(f"Inspection: {L['name']} · {L['time']}")
        st.markdown(f'Severity: <span class="sev sev-{level}">{level}</span>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            st.markdown("**Findings**")
            for x in findings: st.write("• " + x)
        with b:
            st.markdown("**Recommended actions (priority order)**")
            for i, x in enumerate(actions, 1): st.write(f"{i}. {x}")

        st.markdown("### Incident tracking")
        if L["alerts"]:
            edited = st.data_editor(pd.DataFrame(L["alerts"]), hide_index=True, use_container_width=True,
                                    disabled=["Worker", "Alert", "Severity", "Confidence (%)"], key=f"ed_{L['key']}",
                                    column_config={"Status": st.column_config.SelectboxColumn(options=["Open", "Confirmed", "False alarm"]),
                                                   "Note": st.column_config.TextColumn()})
            if st.button("Save to incident log"):
                rec = edited.assign(**{"Logged At": L["time"], "Inspection": L["name"]})
                pd.concat([read_csv_safe(INCIDENT_FILE), rec], ignore_index=True).to_csv(INCIDENT_FILE, index=False)
                st.success("Saved to incident log.")
        else:
            st.success("No missing-PPE alerts. This does not guarantee the whole site is safe.")

        report = "\n".join(["# Safety Inspection Report", f"Image: {L['name']} | Time: {L['time']}", f"**Severity: {level}**", "",
                            "## Findings", *[f"- {x}" for x in findings], "", "## Recommended actions",
                            *[f"{i}. {x}" for i, x in enumerate(actions, 1)], "", "## Trend", agent.trend(), "",
                            "_AI-generated; requires supervisor verification._"])
        st.download_button("⬇️ Download safety report (Markdown)", report, file_name="safety_report.md")
    log = read_csv_safe(INCIDENT_FILE)
    if not log.empty:
        with st.expander("Incident log"): st.dataframe(log.tail(100), use_container_width=True, hide_index=True)
    st.caption("AI-generated alerts are not confirmed incidents; a supervisor must verify each one.")

# ------------------------- Analytics -----------------------------

elif page == "Analytics":
    st.markdown('<div class="sec">Safety Analytics</div>', unsafe_allow_html=True)
    raw = read_history()
    if raw.empty:
        st.info("No inspection history yet. Analyse an image on the Dashboard first.")
    else:
        h = clean(raw)
        h["Time"] = pd.to_datetime(h["Date and Time"], errors="coerce")
        h = h.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)
        d0, d1 = h["Time"].dt.date.min(), h["Time"].dt.date.max()
        f1, f2 = st.columns([2, 1])
        rng = f1.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
        target = f2.slider("Target compliance (%)", 50, 100, 90)
        if len(rng) == 2:
            h = h[(h["Time"].dt.date >= rng[0]) & (h["Time"].dt.date <= rng[1])].reset_index(drop=True)
        h["Inspection"] = range(1, len(h) + 1)
        s = site_stats(h)
        m = st.columns(4)
        with m[0]: kpi("Inspections", len(h), "blue", "📋")
        with m[1]: kpi("Compliance rate", fmt(s["compliance"]), "green", "✓")
        with m[2]: kpi("PPE violations", s["violations"], "orange", "⚠️")
        with m[3]: kpi("Workers monitored", s["people"], "grey", "👷")

        t1, t2, t3, t4 = st.tabs(["Trends", "Violations", "Heatmap", "Workers & score"])
        with t1:
            smooth = st.checkbox("Show 3-inspection moving average", True)
            h["Moving average"] = h["PPE Item Compliance (%)"].rolling(3, min_periods=1).mean()
            fig = px.line(h, x="Inspection", y=["PPE Item Compliance (%)"] + (["Moving average"] if smooth else []),
                          markers=True, title="PPE compliance trend")
            fig.add_hline(y=target, line_dash="dash", line_color="#dc2626", annotation_text=f"Target {target}%")
            fig.update_layout(yaxis_range=[0, 100], yaxis_title="Compliance (%)", legend_title="")
            st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(px.bar(h, x="Inspection", y="Safety Score (illustrative)", title="Illustrative safety score",
                                   hover_data=["Image", "Time"], range_y=[0, 100]), use_container_width=True)
        with t2:
            mode = st.radio("Bar mode", ["group", "stack"], horizontal=True)
            a, b = st.columns([1.4, .6])
            with a:
                st.plotly_chart(px.bar(h, x="Inspection", y=["Missing Hard Hats", "Missing Vests"], barmode=mode,
                                       title="Missing PPE by inspection", color_discrete_sequence=["#dc2626", "#f97316"]),
                                use_container_width=True)
            with b:
                tot = pd.DataFrame({"Type": ["Hard hats", "Vests"], "Count": [h["Missing Hard Hats"].sum(), h["Missing Vests"].sum()]})
                st.plotly_chart(px.pie(tot, names="Type", values="Count", hole=.55, title="Violation mix",
                                       color_discrete_sequence=["#dc2626", "#f97316"]), use_container_width=True)
            h["Cumulative violations"] = h["PPE Violations"].cumsum()
            st.plotly_chart(px.area(h, x="Inspection", y="Cumulative violations", title="Cumulative violations"),
                            use_container_width=True)
        with t3:
            pts = []
            for raw_pts in h["Violation Points"].dropna() if "Violation Points" in h.columns else []:
                try: pts += json.loads(raw_pts)
                except Exception: pass
            if not pts:
                st.info("No violation locations recorded yet.")
            else:
                pdf = pd.DataFrame(pts, columns=["x", "y", "Type"])
                kinds = st.multiselect("Violation type", ["Hard hat", "Vest"], default=["Hard hat", "Vest"])
                pdf = pdf[pdf["Type"].isin(kinds)]
                fig = px.density_heatmap(pdf, x="x", y="y", nbinsx=16, nbinsy=10, color_continuous_scale="Reds",
                                         range_x=[0, 1], range_y=[1, 0], title="Where violations appear in the frame")
                fig.update_layout(xaxis_title="Left → right", yaxis_title="Top → bottom")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Positions are relative to each image frame; most meaningful when images come from the same camera view.")
        with t4:
            a, b = st.columns(2)
            with a:
                st.plotly_chart(px.scatter(h, x="People Detected", y="PPE Violations", color="PPE Item Compliance (%)",
                                           hover_data=["Image"], title="Workers vs violations",
                                           color_continuous_scale="RdYlGn"), use_container_width=True)
            with b:
                st.plotly_chart(px.histogram(h, x="Safety Score (illustrative)", nbins=10, title="Safety score distribution"),
                                use_container_width=True)
        st.caption("Counts are model detections, not confirmed incidents. Compliance is item-level; score is illustrative.")

# ------------------------- History -------------------------------

elif page == "History":
    st.markdown('<div class="sec">Inspection History</div>', unsafe_allow_html=True)
    h = read_history()
    if h.empty:
        st.info("No saved inspections yet. Upload an image on the Dashboard.")
    else:
        q = st.text_input("Filter by image name")
        view = h[h["Image"].astype(str).str.contains(q, case=False, na=False)] if q else h
        st.dataframe(view.drop(columns=["Violation Points"], errors="ignore").tail(200),
                     use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download inspection history (CSV)", h.to_csv(index=False).encode("utf-8"),
                           file_name=os.path.basename(HISTORY_FILE), mime="text/csv")

st.divider()
st.caption("Milestone 2 · Safety Intelligence & Worker Protection | Educational prototype. Model predictions require human verification.")
