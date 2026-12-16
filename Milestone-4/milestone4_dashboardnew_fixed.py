"""BuildSure AI | Milestone 4 - Reporting Intelligence & Enterprise Deployment

Read-only integration layer for the user's M1-M3 CSV outputs.
Install: pip install -r requirements_milestone4.txt
Run: streamlit run milestone4_dashboardnew.py

Optional access control: set env var BUILDSURE_PASSWORD (or a Streamlit secret of the same name).
"""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from io import BytesIO
from xml.sax.saxutils import escape
import re, html, os, hmac, time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

st.set_page_config(page_title="BuildSure AI | M4 Command Center", page_icon="🏗️", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "inputs"

SPECS = {
    "m1": ("M1 · Site risk history", "safety_analysis_history.csv", ["safety_analysis_history*.csv", "*safety*analysis*history*.csv"]),
    "m2h": ("M2 · Safety history", "milestone2_safety_history.csv", ["milestone2_safety_history*.csv", "*milestone*2*safety*history*.csv"]),
    "m2i": ("M2 · Incident / alert log", "milestone2_incident_log.csv", ["milestone2_incident_log*.csv", "*milestone*2*incident*log*.csv"]),
    "m3r": ("M3 · Regulatory register", "milestone3_regulatory_register.csv", ["milestone3_regulatory_register*.csv", "*milestone*3*regulatory*register*.csv"]),
    "m3a": ("M3 · Insurance assessments", "milestone3_insurance_assessments.csv", ["milestone3_insurance_assessments*.csv", "*milestone*3*insurance*assessments*.csv"]),
    "m3c": ("M3 · Rule change log (optional)", "milestone3_rule_changelog.csv", ["milestone3_rule_changelog*.csv", "*milestone*3*rule*changelog*.csv"]),
}
REQUIRED = {
    "m1": ["People Detected", "Risk Level"],
    "m2h": ["People Detected"],
    "m2i": ["Status", "Severity"],
    "m3r": ["Requirement", "Evidence Status", "Reviewer Decision"],
    "m3a": ["Review Status"],
}
# Fields each agent relies on (used for the "data coverage" figure in agent performance).
AGENT_FIELDS = {
    "Site Risk Agent": [("m1", ["Risk Level", "risk_level"])],
    "Safety Agent": [("m2h", ["People Detected"]), ("m2i", ["Status", "Review Status"]), ("m2i", ["Severity", "Priority"])],
    "Compliance Agent": [("m3r", ["Requirement"]), ("m3r", ["Evidence Status"]), ("m3r", ["Reviewer Decision", "Decision"])],
    "Insurance Agent": [("m3a", ["Review Status", "Status"]), ("m3a", ["Missing Information"])],
}
DATE_NAMES = ["Date and Time", "Timestamp", "Date", "Created At", "Detected At", "Datetime", "Time"]
COMP_DATE_NAMES = ["Reviewed At", "Review Date", "Decision Date", "Updated At", "Last Updated", "Date", "Timestamp"]

DOCKERFILE = '''FROM python:3.11-slim
WORKDIR /app
COPY requirements_milestone4.txt .
RUN pip install --no-cache-dir -r requirements_milestone4.txt
COPY . .
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit","run","milestone4_dashboardnew.py","--server.port=8501","--server.address=0.0.0.0"]
'''
REQS = "streamlit>=1.50\npandas>=2.0\nnumpy>=1.24\nplotly>=5.18\nreportlab>=4.0\n"
DEPLOY_GUIDE = """BuildSure AI - Milestone 4 deployment guide

Option A - Docker (any server / cloud VM)
1. Place the dashboard, requirements_milestone4.txt, Dockerfile and the M1-M3 CSV files in one folder.
2. docker build -t buildsure-m4 .
3. docker run -d -p 8501:8501 -e BUILDSURE_PASSWORD=choose-a-password buildsure-m4
4. Open http://<server>:8501 (health check: /_stcore/health).
   To refresh data without rebuilding, mount the CSV folder: -v /path/to/csvs:/app/inputs

Option B - Streamlit Community Cloud
1. Push the folder to a GitHub repository.
2. Create an app pointing at milestone4_dashboardnew.py.
3. Add BUILDSURE_PASSWORD under Secrets to enable the password gate.

Notes
- The app only reads the source CSV files; it never modifies them.
- No external AI API key is required.
"""

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--bg:#07111f;--panel:#101e31;--panel2:#142740;--line:#263e5a;--muted:#91a6bf;--text:#edf5ff;--teal:#5ee2cf;--blue:#80adff;--gold:#f4c36b}
.stApp{background:radial-gradient(ellipse at 12% -8%,#1b3a5b 0%,transparent 38%),radial-gradient(ellipse at 95% 12%,#123a42 0%,transparent 28%),#07111f;color:var(--text)}
.block-container{max-width:1500px;padding-top:1.35rem;padding-bottom:2.8rem}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif;color:var(--text)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1b2d 0%,#091523 100%);border-right:1px solid #263b54}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#a9bdd3}
[data-testid="stSidebar"] .stRadio label{padding:8px 10px;border-radius:9px;font-weight:600}
[data-testid="stSidebar"] .stRadio label:hover{background:#1a3048}
[data-testid="stSidebar"] [data-testid="stExpander"]{border:1px solid #29415c;border-radius:12px;background:#102137}
.hero{position:relative;overflow:hidden;padding:28px 30px;border:1px solid #355777;border-radius:20px;background:linear-gradient(112deg,rgba(17,39,64,.98),rgba(18,49,69,.95) 58%,rgba(17,65,67,.92));margin:2px 0 24px;box-shadow:0 18px 48px #0005}
.hero:after{content:'';position:absolute;width:250px;height:250px;border:1px solid #8ceadd22;border-radius:50%;right:6%;top:-145px;box-shadow:0 0 0 28px #8ceadd0b,0 0 0 58px #8ceadd08}
.eyebrow{color:var(--teal);font-size:10px;letter-spacing:2px;font-weight:800;text-transform:uppercase;margin-bottom:9px}
.hero h1{font-size:clamp(25px,3vw,36px);font-weight:700;margin:0;letter-spacing:-.8px}.hero p{color:#bfd0e2;margin:9px 0 0;font-size:14px;max-width:760px;line-height:1.6}
.metric{position:relative;overflow:hidden;background:linear-gradient(145deg,#172d47,#101d30 80%);border:1px solid #2b4562;border-radius:16px;padding:18px 19px;min-height:132px;box-shadow:0 10px 26px #0003;transition:transform .18s ease,border-color .18s ease}
.metric:hover{transform:translateY(-3px);border-color:#5c8aa8}.metric:before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--accent,#70aaff)}
.metric.teal{--accent:#35c9b5}.metric.blue{--accent:#68a5ff}.metric.amber{--accent:#e9ad4e}.metric.purple{--accent:#ad8bff}.metric.green{--accent:#48c78e}.metric.red{--accent:#ef6974}
.metric.teal{border-color:#286b68}.metric.blue{border-color:#315b88}.metric.amber{border-color:#765b32}.metric.purple{border-color:#58457e}.metric.green{border-color:#2f7054}.metric.red{border-color:#75404a}
.metric.teal .metric-value{color:#7ce5d6}.metric.blue .metric-value{color:#91baff}.metric.amber .metric-value{color:#f3c875}.metric.purple .metric-value{color:#c2aaff}.metric.green .metric-value{color:#79dda8}.metric.red .metric-value{color:#ff9299}
.metric-label{color:#afc1d5;font-size:10px;font-weight:800;letter-spacing:1px;text-transform:uppercase}
.metric-value{color:#f6f9ff;font-family:'Space Grotesk',sans-serif;font-size:30px;font-weight:700;margin-top:13px;line-height:1.05;letter-spacing:-.5px}
.metric-note{color:#8ea5bf;font-size:11px;margin-top:9px}
.kicker{display:flex;align-items:center;gap:10px;color:#72e0d0;font-size:11px;font-weight:800;letter-spacing:1.5px;text-transform:uppercase;margin:26px 0 12px}
.kicker:after{content:'';height:1px;flex:1;background:linear-gradient(90deg,#31536e,transparent)}
.panel{background:linear-gradient(145deg,#142942,#101d2e);border:1px solid #2b4561;border-radius:16px;padding:19px 20px;margin-bottom:14px;box-shadow:0 8px 24px #0002}
.smallmuted{color:#9cb1c8;font-size:12px;line-height:1.6}
div[data-testid="stDataFrame"]{border:1px solid #2b4561;border-radius:13px;overflow:hidden;background:#0e1b2c}
.stButton>button,.stDownloadButton>button{border-radius:11px;font-weight:700;border:1px solid #416887;min-height:43px;transition:all .15s ease}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:linear-gradient(105deg,#1b9b91,#267ac1);border:0;color:white;box-shadow:0 7px 18px #0c777455}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#6bdccc;transform:translateY(-1px)}
[data-testid="stMetric"]{background:linear-gradient(145deg,#142942,#101d2e);border:1px solid #2b4561;padding:14px;border-radius:13px}
[data-testid="stAlert"]{border-radius:12px;border:1px solid #304a66}
[data-testid="stSelectbox"]>div>div,[data-testid="stTextInput"] input{background:#102137;border-color:#304a66;border-radius:10px}
[data-testid="stTabs"] button{font-weight:700}
hr{border-color:#263b56}
footer{visibility:hidden}

/* BuildSure M4 visual refinement */
.stApp{
  background:
    radial-gradient(ellipse at 8% 0%,rgba(40,105,151,.18),transparent 34%),
    radial-gradient(ellipse at 96% 20%,rgba(28,145,133,.12),transparent 28%),
    linear-gradient(180deg,#07111f 0%,#091625 52%,#07111f 100%);
}
.block-container{padding-left:2.2rem;padding-right:2.2rem}
[data-testid="stSidebar"]{box-shadow:12px 0 35px rgba(0,0,0,.18)}
[data-testid="stSidebar"] .stRadio [role="radiogroup"]{gap:5px}
[data-testid="stSidebar"] .stRadio label{
  border:1px solid transparent;
  transition:background .18s ease,border-color .18s ease,transform .18s ease;
}
[data-testid="stSidebar"] .stRadio label:has(input:checked){
  background:linear-gradient(100deg,rgba(36,150,145,.20),rgba(54,112,169,.16));
  border-color:#3c7186;
  box-shadow:inset 3px 0 0 #5ee2cf;
}
[data-testid="stSidebar"] .stRadio label:hover{transform:translateX(2px)}
.hero{
  padding:32px 34px;
  border-radius:22px;
  background:
    radial-gradient(circle at 88% 30%,rgba(94,226,207,.15),transparent 22%),
    linear-gradient(115deg,#112943 0%,#12334b 56%,#104447 100%);
}
.hero h1{line-height:1.12}
.metric{
  min-height:146px;
  padding:20px;
  background:linear-gradient(150deg,rgba(27,52,79,.98),rgba(13,28,46,.98));
}
.metric-value{font-size:clamp(25px,2.2vw,32px);overflow-wrap:anywhere}
.metric-label{line-height:1.45;min-height:29px}
.panel{
  background:linear-gradient(145deg,rgba(22,46,71,.96),rgba(13,28,45,.98));
  border-color:#2b4968;
}
.kicker{margin-top:30px;font-size:10px;letter-spacing:1.8px}
div[data-testid="stPlotlyChart"]{
  border:1px solid rgba(54,83,112,.72);
  border-radius:15px;
  padding:8px 8px 2px;
  background:linear-gradient(145deg,rgba(17,36,57,.72),rgba(10,24,40,.6));
}
div[data-testid="stDataFrame"]{box-shadow:0 10px 25px rgba(0,0,0,.12)}
.stButton>button,.stDownloadButton>button{
  min-height:46px;
  letter-spacing:.1px;
  box-shadow:0 5px 14px rgba(0,0,0,.13);
}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{
  background:linear-gradient(105deg,#168f88,#286fb4);
}
[data-testid="stExpander"]{
  border:1px solid #2b4561;
  border-radius:13px;
  background:rgba(16,33,53,.55);
}
[data-testid="stTabs"] button{
  border-radius:9px 9px 0 0;
  padding-top:9px;padding-bottom:9px;
}
[data-testid="stCaptionContainer"]{color:#91a6bf}
.page-strip{
  display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:10px 14px;margin:-8px 0 20px;
  border:1px solid #263f5a;border-radius:12px;
  background:linear-gradient(90deg,rgba(19,42,65,.88),rgba(13,31,48,.72));
}
.page-strip .crumb{font-size:10px;font-weight:800;letter-spacing:1.4px;color:#9eb6ce}
.page-strip .state{
  font-size:9px;font-weight:800;letter-spacing:1px;color:#7ce4d5;
  border:1px solid #3b8079;border-radius:20px;padding:5px 9px;
  background:rgba(46,160,143,.10);white-space:nowrap;
}
.agent-step{
  border:1px solid #2d4b68;border-radius:14px;padding:15px 17px;
  background:linear-gradient(110deg,rgba(22,47,73,.95),rgba(13,29,46,.96));
  box-shadow:0 7px 18px rgba(0,0,0,.12);
}
.agent-step-title{font-weight:800;color:#edf5ff;font-size:14px}
.agent-step-desc{color:#9eb4ca;font-size:12px;line-height:1.55;margin-top:5px}
div[data-testid="stMetric"]{box-shadow:0 8px 20px rgba(0,0,0,.12)}
/* Compact layout */
.hero{padding:30px 26px 22px;margin:0 0 16px}.hero:after{display:none}.hero h1{font-size:clamp(22px,2.4vw,30px)}.hero p{margin-top:6px;font-size:13px}
.metric{min-height:112px;padding:16px 18px}.kicker{margin:20px 0 10px}.panel{padding:16px 18px}
[data-testid="stTabs"] [role="tablist"]{gap:6px;margin-bottom:10px}
/* M4 additions: recommendations + agent performance bars */
.rec{border:1px solid #2d4b68;border-left:4px solid var(--rc,#68a5ff);border-radius:12px;padding:12px 15px;margin-bottom:10px;background:linear-gradient(110deg,rgba(22,47,73,.95),rgba(13,29,46,.96))}
.rec.high{--rc:#ef6974}.rec.medium{--rc:#e9ad4e}.rec.low{--rc:#48c78e}
.rec-title{font-weight:700;color:#edf5ff;font-size:13px}
.rec-meta{color:#7ce4d5;font-size:10px;font-weight:800;letter-spacing:1px;text-transform:uppercase;margin-bottom:4px}
.rec-step{color:#a9bdd3;font-size:12px;line-height:1.55;margin-top:4px}
.perf-row{margin:12px 0}
.perf-head{display:flex;justify-content:space-between;font-size:12px;color:#c9d8e8;margin-bottom:5px}
.perf-track{height:8px;border-radius:6px;background:#1b3047;overflow:hidden}
.perf-fill{height:100%;border-radius:6px}
@media (max-width: 900px){
  .block-container{padding-left:1rem;padding-right:1rem}
  .hero{padding:23px 21px}
}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------
# Optional access control (enabled only when BUILDSURE_PASSWORD is set)
# ----------------------------------------------------------------------------------------------
def configured_password():
    pw = os.environ.get("BUILDSURE_PASSWORD", "")
    if not pw:
        try:
            pw = str(st.secrets.get("BUILDSURE_PASSWORD", ""))
        except Exception:
            pw = ""
    return pw


def access_gate():
    pw = configured_password()
    if not pw or st.session_state.get("m4_auth_ok"):
        return bool(pw)
    st.markdown('<div class="hero"><div class="eyebrow">SECURE ACCESS</div><h1>BuildSure AI Command Center</h1><p>Enter the access password to open the dashboard.</p></div>', unsafe_allow_html=True)
    entered = st.text_input("Access password", type="password", key="m4_pw")
    if st.button("Sign in", type="primary"):
        if hmac.compare_digest(entered.encode(), pw.encode()):
            st.session_state["m4_auth_ok"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


PROTECTED = access_gate()


# ----------------------------------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------------------------------
def read_csv(path_or_file):
    errors=[]
    for enc in ("utf-8-sig","utf-8","cp1252","latin1"):
        try:
            if hasattr(path_or_file,"seek"): path_or_file.seek(0)
            return pd.read_csv(path_or_file,encoding=enc,on_bad_lines="warn")
        except Exception as e: errors.append(str(e))
    raise ValueError("Unable to read CSV: " + " | ".join(errors[-2:]))


def discover(key):
    """Find expected CSVs quickly in the app/input folders; recurse only as fallback."""
    _, canonical, patterns = SPECS[key]
    for root in (BASE_DIR, INPUT_DIR):
        exact = root / canonical
        if exact.is_file():
            return exact
        if root.is_dir():
            for pattern in patterns:
                matches = sorted(root.glob(pattern), key=lambda x: x.stat().st_mtime, reverse=True)
                if matches:
                    return matches[0]

    ignored = {".venv", "venv", "env", "__pycache__", ".git", "site-packages"}
    try:
        roots = [p for p in BASE_DIR.iterdir() if p.is_dir() and p.name.lower() not in ignored]
    except OSError:
        roots = []
    found = []
    for root in roots:
        for pattern in patterns:
            try:
                found.extend(x for x in root.rglob(pattern) if x.is_file())
            except OSError:
                continue
    if not found:
        return None
    exact = [p for p in found if p.name.lower() == canonical.lower()]
    return sorted(exact or found, key=lambda x: x.stat().st_mtime, reverse=True)[0]


def classify_upload(name):
    n=re.sub(r"[^a-z0-9]","",Path(name).name.lower())
    tokens={"m1":"safetyanalysishistory","m2h":"milestone2safetyhistory","m2i":"milestone2incidentlog","m3r":"milestone3regulatoryregister","m3a":"milestone3insuranceassessments","m3c":"milestone3rulechangelog"}
    return next((k for k,v in tokens.items() if v in n),None)


@st.cache_data(show_spinner=False)
def read_csv_cached(path, modified_ns, file_size):
    """Cache local CSV parsing; mtime/size changes automatically invalidate the cache."""
    return read_csv(path)


def load_all(uploads):
    data = {}; meta = {}
    for key, (label, _, _) in SPECS.items():
        p = discover(key)
        if p:
            try:
                stat = p.stat()
                df = read_csv_cached(str(p), stat.st_mtime_ns, stat.st_size)
                data[key] = df
                meta[key] = {"status": "Connected", "source": str(p), "rows": len(df)}
            except Exception as e:
                data[key] = pd.DataFrame()
                meta[key] = {"status": "Read error", "source": str(p), "rows": 0, "error": str(e)}
        else:
            data[key] = pd.DataFrame()
            meta[key] = {"status": "Not found", "source": "", "rows": 0}

    for f in uploads or []:
        key = classify_upload(f.name)
        if not key:
            continue
        try:
            df = read_csv(f)
            data[key] = df
            meta[key] = {"status": "Session upload", "source": f.name, "rows": len(df)}
        except Exception as e:
            meta[key] = {"status": "Upload error", "source": f.name, "rows": 0, "error": str(e)}
    return data, meta


def col(df,names):
    lookup={str(c).strip().lower():c for c in df.columns}
    for n in names:
        if n.lower() in lookup:return lookup[n.lower()]
    return None


def numeric(df,names):
    c=col(df,names)
    return pd.to_numeric(df[c],errors="coerce") if c else pd.Series(dtype=float)


def total(df,names):
    s=numeric(df,names).dropna(); return float(s.sum()) if len(s) else None


def mean(df,names):
    s=numeric(df,names).dropna(); return float(s.mean()) if len(s) else None


def latest(df,date_names):
    if df.empty:return None
    c=col(df,date_names)
    if c:
        d=pd.to_datetime(df[c],errors="coerce",dayfirst=True)
        if d.notna().any(): return df.loc[d.idxmax()]
    return df.iloc[-1]


def fmt(v,suffix="",dec=0):
    if v is None or pd.isna(v):return "Not available"
    if isinstance(v,(int,float)):return f"{v:,.{dec}f}{suffix}"
    return str(v)


def pct(n,d):
    return None if n is None or not d else 100.0*n/d


def validate(data):
    rows=[]
    for key,(label,_,_) in SPECS.items():
        if key=="m3c": continue
        df=data[key]
        if df.empty: rows.append({"Source":label,"Validation":"Missing / empty","Rows":0,"Column check":"No data loaded"}); continue
        missing=[x for x in REQUIRED[key] if col(df,[x]) is None]
        rows.append({"Source":label,"Validation":"Ready" if not missing else "Partial","Rows":len(df),"Column check":"All key fields found" if not missing else "Missing: "+", ".join(missing)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Status classification (tolerant matching, with an explicit "Other" bucket so nothing is silent)
# ----------------------------------------------------------------------------------------------
def alert_state(status):
    s=status.fillna("Unknown").astype(str).str.lower().str.strip()
    op=s.str.contains("open|pending|unresolved|draft|await|in progress|unreviewed|unverified|not reviewed|not verified|^new$",regex=True)
    dis=s.str.contains("dismiss|reject|false",regex=True)
    conf=s.str.contains("confirm|verif",regex=True)
    clo=s.str.contains("closed|resolv|complete",regex=True)
    return pd.Series(np.select([op,dis,conf,clo],["Open","Dismissed","Confirmed","Closed"],default="Other"),index=s.index)


def insurance_state(status):
    s=status.fillna("Unknown").astype(str).str.lower().str.strip()
    draft=s.str.contains("draft|pending|open|not reviewed|unreviewed|await",regex=True)
    done=s.str.contains("review|complete|verified|approved",regex=True)&~draft
    return pd.Series(np.select([draft,done],["Draft","Reviewed"],default="Other"),index=s.index)


# ----------------------------------------------------------------------------------------------
# Agents
# ----------------------------------------------------------------------------------------------
def site_agent(df):
    s=[]; out={"records":len(df) if not df.empty else None,"risk_counts":{}}
    if df.empty:return s,out
    rc=col(df,["Risk Level","risk_level"])
    if rc:
        out["risk_counts"]=df[rc].fillna("Unknown").astype(str).str.upper().value_counts().to_dict()
        r=latest(df,["Date and Time","Date","Timestamp"]); level=str(r[rc]).upper() if r is not None else "UNKNOWN"
        if level in {"HIGH","CRITICAL"}: s.append(["Site Risk Agent","High",f"Latest M1 risk level is {level}",f"Latest source record; {len(df)} M1 history rows.","Review the source image and assign corrective action to a site supervisor."])
        elif level=="MEDIUM": s.append(["Site Risk Agent","Medium","Latest M1 risk level is Medium","Latest recorded M1 risk field.","Verify the PPE observations and site conditions."])
    return s,out


def safety_agent(hist,alerts):
    s=[]; out={"inspections":len(hist) if not hist.empty else None}
    if not hist.empty:
        comp=mean(hist,["PPE Item Compliance (%)","PPE Compliance (%)","Compliance (%)","Workers Compliant"])
        # Workers Compliant is a count, not a percentage; only use it if it is actually percent-like.
        if col(hist,["PPE Item Compliance (%)","PPE Compliance (%)","Compliance (%)"]): out["mean_ppe_compliance_pct"]=comp
        mh=total(hist,["Missing Hard Hats","Missing Helmets","Missing Helmets Count"]); mv=total(hist,["Missing Vests","Missing Safety Vests"])
        out.update({"missing_hard_hats":mh,"missing_vests":mv})
        if out.get("mean_ppe_compliance_pct") is not None and comp<70:
            s.append(["Safety Agent","High" if comp<50 else "Medium","Recorded PPE compliance is below 70%",f"Mean of available M2 compliance percentages: {comp:.1f}%.","Review low-compliance records and verify conditions with the supervisor."])
        if (mh is not None and mh>0) or (mv is not None and mv>0):
            s.append(["Safety Agent","Medium","Missing PPE observations exist",f"M2 totals: missing hard hats {fmt(mh)}; missing vests {fmt(mv)}.","Inspect linked images and record verified corrective actions."])
    if not alerts.empty:
        sc=col(alerts,["Status","Review Status"]); vc=col(alerts,["Severity","Priority"])
        state=alert_state(alerts[sc]) if sc else pd.Series(["Other"]*len(alerts),index=alerts.index)
        sev=alerts[vc].fillna("Unknown").astype(str).str.lower().str.strip() if vc else pd.Series(["unknown"]*len(alerts),index=alerts.index)
        opened=state=="Open"; confirmed=state=="Confirmed"; dismissed=state=="Dismissed"; closed=state=="Closed"
        high=int((opened & sev.isin(["high","critical"])).sum())
        out.update({"alerts":len(alerts),"open_alerts":int(opened.sum()),"confirmed_alerts":int(confirmed.sum()),"dismissed_alerts":int(dismissed.sum()),"closed_alerts":int(closed.sum()),"high_open_alerts":high,"unrecognised_status_values":int((state=="Other").sum())})
        if opened.any(): s.append(["Safety Agent","High" if high else "Medium",f"{int(opened.sum())} M2 alert(s) remain open / pending",f"{high} open alerts are High/Critical; {int(confirmed.sum())} marked confirmed/verified.","Ask an authorised supervisor to confirm or dismiss each alert."])
        if (state=="Other").any(): s.append(["Safety Agent","Low",f"{int((state=='Other').sum())} alert(s) have an unrecognised status value","Status text did not match any known open / confirmed / dismissed / closed wording.","Standardise the Status values in the M2 incident log."])
    return s,out


def compliance_agent(df):
    s=[]; out={"requirements":len(df) if not df.empty else None}
    if df.empty:return s,out
    dc=col(df,["Reviewer Decision","Decision"]); ec=col(df,["Evidence Status"])
    dec=df[dc].fillna("Not reviewed").astype(str).str.strip().str.lower() if dc else pd.Series(dtype=str)
    ev=df[ec].fillna("Not provided").astype(str).str.strip().str.lower() if ec else pd.Series(dtype=str)
    pending=int((dec.isin(["not reviewed","pending",""])|dec.str.contains("await|unreviewed")).sum()) if len(dec) else None
    absent=int(ev.isin(["not provided","", "unknown"]).sum()) if len(ev) else None
    out.update({"not_reviewed":pending,"evidence_not_provided":absent})
    if pending is not None: out["reviewed"]=len(df)-pending
    if pending: s.append(["Compliance Agent","Medium",f"{pending} regulatory requirement(s) await reviewer decision","Counted from Reviewer Decision in the M3 register.","Have an authorised reviewer assess applicability and enter a decision."])
    if absent: s.append(["Compliance Agent","Medium",f"{absent} requirement(s) have no evidence recorded","Evidence Status is Not provided, blank or unknown.","Attach genuine supporting evidence before a reviewer makes a determination."])
    return s,out


def insurance_agent(df):
    s=[]; out={"assessments":len(df) if not df.empty else None}
    if df.empty:return s,out
    c=col(df,["Review Status","Status"])
    if c:
        state=insurance_state(df[c])
        draft=int((state=="Draft").sum()); reviewed=int((state=="Reviewed").sum())
        out.update({"draft_assessments":draft,"reviewed_assessments":reviewed,"unrecognised_status_values":int((state=="Other").sum())})
        if draft:s.append(["Insurance Agent","Medium",f"{draft} insurance assessment(s) need review","Status read from the M3 insurance assessment register.","Complete evidence and review fields with the responsible reviewer."])
    mc=col(df,["Missing Information"])
    if mc: out["records_with_missing_information"]=int(df[mc].fillna("").astype(str).str.strip().ne("").sum())
    return s,out


# ----------------------------------------------------------------------------------------------
# Construction Risk Intelligence Engine (transparent, rule-based; consumes agent outputs)
# ----------------------------------------------------------------------------------------------
def risk_band(idx):
    if idx is None: return "Not available"
    return "Low" if idx<25 else "Moderate" if idx<50 else "Elevated" if idx<75 else "High"


def intelligence_engine(r):
    """Project Risk Index (0-100, higher = more attention needed).
    Each available agent contributes a 0-1 'concern' share with equal weight; unavailable agents are
    excluded (never treated as zero) and the coverage is reported."""
    comps=[]
    rc=(r.get("Site Risk Agent",{}) or {}).get("risk_counts") or {}; n=sum(rc.values())
    if n: comps.append(("Site risk",1.0,sum(v for k,v in rc.items() if k in ("HIGH","CRITICAL"))/n,"Share of M1 records rated High / Critical"))
    f=r.get("Safety Agent",{}) or {}; a=f.get("alerts")
    if a: comps.append(("Safety alerts",1.0,0.5*(f.get("open_alerts",0)/a)+0.5*(f.get("high_open_alerts",0)/a),"Half open-alert share + half High/Critical-open share"))
    c=r.get("Compliance Agent",{}) or {}; q=c.get("requirements")
    if q: comps.append(("Regulatory compliance",1.0,0.5*((c.get("not_reviewed") or 0)/q)+0.5*((c.get("evidence_not_provided") or 0)/q),"Half unreviewed share + half missing-evidence share"))
    i=r.get("Insurance Agent",{}) or {}; t=i.get("assessments")
    if t and i.get("draft_assessments") is not None: comps.append(("Insurance evidence",1.0,i["draft_assessments"]/t,"Share of assessments still in draft / pending"))
    if not comps:
        return {"index":None,"band":"Not available","coverage":0,"components":pd.DataFrame(columns=["Component","Concern %","Points of index","Basis"])}
    sw=sum(x[1] for x in comps); index=100*sum(x[1]*x[2] for x in comps)/sw
    df=pd.DataFrame([{"Component":x[0],"Concern %":round(100*x[2],1),"Points of index":round(100*x[1]*x[2]/sw,1),"Basis":x[3]} for x in comps])
    return {"index":index,"band":risk_band(index),"coverage":len(comps),"components":df}


def build_handoffs(results,engine):
    rows=[]
    def add(frm,to,payload,ok): rows.append({"From":frm,"To":to,"Information passed":payload,"Status":"Delivered" if ok else "Unavailable"})
    s=results.get("Site Risk Agent",{}); f=results.get("Safety Agent",{}); c=results.get("Compliance Agent",{}); i=results.get("Insurance Agent",{})
    add("Site Risk Agent","Intelligence Engine",f"Risk-level counts ({sum((s.get('risk_counts') or {}).values())} records)",bool(s.get("risk_counts")))
    add("Safety Agent","Intelligence Engine",f"Alert states ({f.get('open_alerts','n/a')} open)",f.get("alerts") is not None)
    add("Compliance Agent","Intelligence Engine",f"Review / evidence status ({c.get('requirements','n/a')} requirements)",c.get("requirements") is not None)
    add("Insurance Agent","Intelligence Engine",f"Assessment status ({i.get('assessments','n/a')} assessments)",i.get("assessments") is not None)
    add("Intelligence Engine","Reporting Agent",f"Risk index {fmt(engine['index'],'',0)} ({engine['band']}) + prioritised signals",engine["index"] is not None)
    return pd.DataFrame(rows)


def coverage_pct(data,name):
    fields=AGENT_FIELDS[name]
    ok=sum(1 for k,names in fields if not data[k].empty and col(data[k],names) is not None)
    return round(100*ok/len(fields))


@st.cache_data(show_spinner=False)
def orchestrate(data):
    started=datetime.now(); all_s=[]; results={}; log=[]
    agents=[("Site Risk Agent",lambda:site_agent(data["m1"])),("Safety Agent",lambda:safety_agent(data["m2h"],data["m2i"])),("Compliance Agent",lambda:compliance_agent(data["m3r"])),("Insurance Agent",lambda:insurance_agent(data["m3a"]))]
    for name,fn in agents:
        t0=time.perf_counter()
        try:
            sig,res=fn(); all_s.extend(sig); results[name]=res
            log.append({"Agent":name,"Execution":"Completed","Signals":len(sig),"Data coverage %":coverage_pct(data,name),"Runtime ms":round(1000*(time.perf_counter()-t0),1)})
        except Exception as e:
            results[name]={"error":str(e)}
            log.append({"Agent":name,"Execution":"Error","Signals":0,"Data coverage %":0,"Runtime ms":round(1000*(time.perf_counter()-t0),1),"Details":str(e)})
    # Intelligence engine consumes the agent outputs
    t0=time.perf_counter(); engine=intelligence_engine(results); eng_sig=[]
    if engine["index"] is not None and engine["index"]>=50:
        eng_sig.append(["Intelligence Engine","High" if engine["index"]>=75 else "Medium",f"Project Risk Index is {engine['index']:.0f}/100 ({engine['band']})","Computed from the agent outputs; see the index component table.","Prioritise the highest-contributing component and review its open items."])
    f=results.get("Safety Agent",{}); s=results.get("Site Risk Agent",{}); rc=s.get("risk_counts") or {}
    if (f.get("high_open_alerts") or 0)>0 and (rc.get("HIGH",0)+rc.get("CRITICAL",0))>0:
        eng_sig.append(["Intelligence Engine","High","Site risk and safety alerts point the same way",f"{f['high_open_alerts']} High/Critical alert(s) are open and M1 contains High/Critical risk records.","Treat as a correlated concern: assign one supervisor to review both the images and the open alerts."])
    all_s.extend(eng_sig)
    log.append({"Agent":"Intelligence Engine","Execution":"Completed","Signals":len(eng_sig),"Data coverage %":round(100*engine["coverage"]/4),"Runtime ms":round(1000*(time.perf_counter()-t0),1)})
    log.append({"Agent":"Reporting Agent","Execution":"Completed","Signals":len(all_s),"Data coverage %":round(100*engine["coverage"]/4),"Runtime ms":0.0})
    df=pd.DataFrame(all_s,columns=["Agent","Priority","Signal","Evidence","Recommended next step"])
    if not df.empty: df["_sort"]=df.Priority.map({"High":0,"Medium":1,"Low":2}).fillna(9); df=df.sort_values(["_sort","Agent"]).drop(columns="_sort")
    return {"results":results,"signals":df.reset_index(drop=True),"log":pd.DataFrame(log),"engine":engine,"handoffs":build_handoffs(results,engine),
            "seconds":(datetime.now()-started).total_seconds(),"executed_at":started.strftime("%Y-%m-%d %H:%M:%S")}


# ----------------------------------------------------------------------------------------------
# Trends, analytics and indicative forecast
# ----------------------------------------------------------------------------------------------
def day_series(df,names):
    """Return the best parseable date column, tolerating common header/format variations."""
    if df is None or df.empty:
        return None
    wanted={str(x).strip().lower() for x in names}
    candidates=[c for c in df.columns if str(c).strip().lower() in wanted]
    # Also accept practical variants such as Inspection Date / Alert Date / Created On.
    if not candidates:
        candidates=[c for c in df.columns if any(token in str(c).strip().lower() for token in ("date","timestamp","datetime","created at","reviewed at","updated at"))]
    best=None; best_valid=-1
    for candidate in candidates:
        raw=df[candidate]
        try:
            parsed=pd.to_datetime(raw,errors="coerce",dayfirst=True,format="mixed")
        except (TypeError, ValueError):
            parsed=pd.to_datetime(raw,errors="coerce",dayfirst=True)
        valid=int(parsed.notna().sum())
        if valid>best_valid:
            best=parsed.dt.normalize(); best_valid=valid
    return best if best_valid>0 else None


def incident_daily(alerts):
    if alerts.empty: return None
    d=day_series(alerts,DATE_NAMES)
    if d is None or d.notna().sum()==0: return None
    sc=col(alerts,["Status","Review Status"])
    state=alert_state(alerts[sc]) if sc else pd.Series("Other",index=alerts.index)
    t=pd.DataFrame({"Date":d,"State":state}).dropna(subset=["Date"])
    return t.groupby(["Date","State"]).size().reset_index(name="Alerts")


def compliance_cumulative(df):
    if df.empty: return None
    d=day_series(df,COMP_DATE_NAMES); dc=col(df,["Reviewer Decision","Decision"])
    if d is None or not dc: return None
    dec=df[dc].fillna("").astype(str).str.strip().str.lower()
    done=~(dec.isin(["not reviewed","pending",""])|dec.str.contains("await|unreviewed"))
    t=pd.DataFrame({"Date":d[done]}).dropna()
    if t.empty: return None
    daily=t.groupby("Date").size().sort_index().cumsum().reset_index(name="Reviewed (cumulative)")
    daily["Review completion %"]=100*daily["Reviewed (cumulative)"]/len(df)
    return daily


def severity_series(df):
    rc=col(df,["Risk Level","risk_level"]); d=day_series(df,DATE_NAMES) if not df.empty else None
    if not rc or d is None: return None
    m={"LOW":1,"MEDIUM":2,"HIGH":3,"CRITICAL":4}
    t=pd.DataFrame({"d":d,"v":df[rc].astype(str).str.upper().str.strip().map(m)}).dropna()
    return t.groupby("d").v.mean() if len(t) else None


def forecast_series(series,horizon=7):
    """Indicative straight-line trend. Needs at least 5 distinct days; never presented as a prediction of incidents."""
    if series is None or len(series)<5: return None
    x=(series.index-series.index[0]).days.values.astype(float); y=series.values.astype(float)
    slope,inter=np.polyfit(x,y,1)
    sd=float((y-(slope*x+inter)).std())
    fx=np.arange(x[-1]+1,x[-1]+1+horizon)
    fy=np.clip(slope*fx+inter,1,4)
    dates=series.index[0]+pd.to_timedelta(fx,unit="D")
    return pd.DataFrame({"Date":dates,"Forecast":fy,"Lower":np.clip(fy-1.96*sd,1,4),"Upper":np.clip(fy+1.96*sd,1,4)}),float(slope)


# ----------------------------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------------------------
def build_report(data,meta,run,validation):
    r=run["results"]; eng=run["engine"]
    lines=["# BuildSure AI — Executive Construction Risk Intelligence Report",f"\nGenerated: {datetime.now():%Y-%m-%d %H:%M:%S}","\n## Executive summary","This report consolidates available M1 site-risk history, M2 safety records and M3 compliance/insurance registers. Source record counts are kept separate because records may overlap.",
           f"\n**Project Risk Index:** {fmt(eng['index'],'/100',0)} ({eng['band']}) — based on {eng['coverage']} of 4 agents.","\n## Source coverage"]
    for k,(label,_,_) in SPECS.items():
        m=meta[k]; lines.append(f"- **{label}:** {m['status']} · rows: {m['rows']} · source: {m['source'] or 'Not connected'}")
    for title,agent in [("Milestone 1 — Site risk","Site Risk Agent"),("Milestone 2 — Safety","Safety Agent"),("Milestone 3 — Compliance","Compliance Agent"),("Milestone 3 — Insurance","Insurance Agent")]:
        lines += [f"\n## {title}"]
        for k,v in r.get(agent,{}).items(): lines.append(f"- {k.replace('_',' ').title()}: {v if v is not None else 'Not available'}")
    lines.append("\n## Risk index components")
    if eng["components"].empty: lines.append("No components available.")
    else:
        for _,x in eng["components"].iterrows(): lines.append(f"- {x['Component']}: concern {x['Concern %']}% · {x['Points of index']} index points · {x['Basis']}")
    lines.append("\n## Prioritised signals")
    if run["signals"].empty: lines.append("No action signals generated. This must not be interpreted as a clean-site finding when source coverage or required fields are unavailable.")
    else:
        for _,x in run["signals"].iterrows(): lines.append(f"\n### {x.Priority} — {x.Signal}\n- Agent: {x.Agent}\n- Evidence: {x.Evidence}\n- Next step: {x['Recommended next step']}")
    lines.append("\n## Data validation")
    for _,x in validation.iterrows(): lines.append(f"- {x.Source}: {x.Validation}; rows={x.Rows}; {x['Column check']}")
    lines += ["\n## Scope and limitations","- PPE detections and M2 alerts are observations; a supervisor must verify them before they are treated as confirmed incidents.","- Regulatory decisions are copied from the reviewer register; this is not a legal compliance certificate.","- Insurance records organise evidence for human review; this app does not calculate insurer scores, premiums, claim probabilities or claim eligibility.","- Missing data is shown as unavailable and is not assumed to be zero.","- The Project Risk Index is a transparent, rule-based triage indicator (see components); it is not an insurer score or engineering assessment.","- The forecast on the Trends page is an indicative straight-line trend of recorded M1 risk levels, not a prediction of incidents."]
    return "\n".join(lines)


def _pdf_text(value, limit=180):
    """Return safe, printable text for ReportLab's built-in fonts."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        value = "Not available"
    value = str(value).replace("\n", " ").replace("\r", " ")
    value = value.encode("latin-1", "replace").decode("latin-1")
    return escape(value[:limit])


def _pdf_dataframe(story, df, title, styles, max_rows=24, max_cols=7):
    story.append(Paragraph(_pdf_text(title), styles["Section"]))
    if df is None or df.empty:
        story.append(Paragraph("No records are available in this connected source.", styles["BodySmall"]))
        story.append(Spacer(1, 5 * mm))
        return
    view = df.copy().iloc[:max_rows, :max_cols]
    headers = [Paragraph(f"<b>{_pdf_text(c, 45)}</b>", styles["TableHead"]) for c in view.columns]
    rows = [headers]
    for _, record in view.iterrows():
        rows.append([Paragraph(_pdf_text(v, 110), styles["TableCell"]) for v in record.tolist()])
    available = landscape(A4)[0] - 28 * mm
    col_width = available / max(1, len(headers))
    table = Table(rows, colWidths=[col_width] * len(headers), repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f3f6fa")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1c2b3a")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(table)
    if len(df) > max_rows or len(df.columns) > max_cols:
        story.append(Paragraph(f"Showing first {min(len(df), max_rows)} rows and first {min(len(df.columns), max_cols)} columns of {len(df)} records.", styles["BodySmall"]))
    story.append(Spacer(1, 5 * mm))


def build_pdf_report(report_type, data, meta, run, validation):
    """Create a formatted PDF using only the currently loaded M1-M3 records."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=landscape(A4), rightMargin=14*mm, leftMargin=14*mm,
        topMargin=15*mm, bottomMargin=15*mm, title=f"BuildSure AI - {report_type}",
        author="BuildSure AI | Milestone 4"
    )
    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("BS_Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=colors.HexColor("#12304a"), alignment=TA_LEFT, spaceAfter=5),
        "Subtitle": ParagraphStyle("BS_Subtitle", parent=base["Normal"], fontSize=9, leading=13, textColor=colors.HexColor("#526579"), spaceAfter=12),
        "Section": ParagraphStyle("BS_Section", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=colors.HexColor("#087f79"), spaceBefore=8, spaceAfter=6),
        "Body": ParagraphStyle("BS_Body", parent=base["BodyText"], fontSize=9, leading=13, textColor=colors.HexColor("#243447"), spaceAfter=5),
        "BodySmall": ParagraphStyle("BS_BodySmall", parent=base["BodyText"], fontSize=7.5, leading=10, textColor=colors.HexColor("#526579"), spaceAfter=5),
        "TableHead": ParagraphStyle("BS_TableHead", parent=base["BodyText"], fontSize=7.2, leading=9, textColor=colors.white),
        "TableCell": ParagraphStyle("BS_TableCell", parent=base["BodyText"], fontSize=7, leading=9, textColor=colors.HexColor("#1c2b3a")),
    }
    story = [
        Paragraph("BUILDSURE AI | CONSTRUCTION SAFETY INTELLIGENCE", styles["Subtitle"]),
        Paragraph(_pdf_text(report_type), styles["Title"]),
        Paragraph(f"Milestone 4 Reporting Agent | Generated {datetime.now():%d %B %Y, %I:%M %p}", styles["Subtitle"]),
        Paragraph("This report is generated from the currently connected M1, M2 and M3 CSV records. Source record counts are kept separate; records may overlap.", styles["Body"]),
    ]
    results = run.get("results", {})
    signals = run.get("signals", pd.DataFrame())
    eng = run.get("engine", {"index": None, "band": "Not available", "components": pd.DataFrame()})

    if report_type in ("Consolidated Project Report", "Executive Risk Summary"):
        story.append(Paragraph("Executive snapshot", styles["Section"]))
        snapshot = [
            ["Project Risk Index (rule-based)", f"{fmt(eng['index'], '/100', 0)} - {eng['band']}"],
            ["M1 site analyses", fmt(results.get("Site Risk Agent", {}).get("records"))],
            ["M2 inspections", fmt(results.get("Safety Agent", {}).get("inspections"))],
            ["Open M2 alerts", fmt(results.get("Safety Agent", {}).get("open_alerts"))],
            ["M3 reviews pending", fmt(results.get("Compliance Agent", {}).get("not_reviewed"))],
            ["Insurance drafts", fmt(results.get("Insurance Agent", {}).get("draft_assessments"))],
        ]
        snap = Table([[Paragraph(f"<b>{_pdf_text(a)}</b>", styles["TableCell"]), Paragraph(_pdf_text(b), styles["TableCell"])] for a,b in snapshot], colWidths=[65*mm, 45*mm])
        snap.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#edf3f8")),("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#cbd5e1")),("PADDING",(0,0),(-1,-1),7)]))
        story.extend([snap, Spacer(1, 5*mm)])
        _pdf_dataframe(story, eng.get("components"), "Project Risk Index components", styles)
        _pdf_dataframe(story, signals, "Executive recommendations: priority signals and next steps", styles)

    if report_type in ("Consolidated Project Report", "Daily Site Safety Report"):
        _pdf_dataframe(story, data.get("m1"), "M1 | Site risk history", styles)
        _pdf_dataframe(story, data.get("m2h"), "M2 | Safety inspection history", styles)
        _pdf_dataframe(story, data.get("m2i"), "M2 | Incident and alert review log", styles)

    if report_type in ("Consolidated Project Report", "Compliance Status Report"):
        _pdf_dataframe(story, data.get("m3r"), "M3 | Regulatory register and reviewer decisions", styles)
        if not data.get("m3c", pd.DataFrame()).empty:
            _pdf_dataframe(story, data.get("m3c"), "M3 | Regulatory change log", styles)

    if report_type in ("Consolidated Project Report", "Insurance Evidence Report"):
        _pdf_dataframe(story, data.get("m3a"), "M3 | Insurance assessment and missing information", styles)

    if report_type in ("Consolidated Project Report", "Executive Risk Summary"):
        _pdf_dataframe(story, validation, "Source validation", styles)
        story.append(Paragraph("Scope, review and limitations", styles["Section"]))
        limits = [
            "PPE detections and M2 alerts are observations; an authorised supervisor must verify them before they are treated as confirmed incidents.",
            "Regulatory reviewer decisions are reproduced from the register. This report is not a legal compliance certificate.",
            "Insurance information is organised for human review. No insurer score, premium, claim probability or claim eligibility decision is produced.",
            "Missing information is not treated as zero, compliant or complete. The Project Risk Index is a transparent rule-based triage indicator, not an insurer score or engineering assessment.",
        ]
        for item in limits:
            story.append(Paragraph("- " + _pdf_text(item), styles["BodySmall"]))

    def footer(canvas, document):
        canvas.saveState()
        w, h = landscape(A4)
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.line(14*mm, 11*mm, w-14*mm, 11*mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(14*mm, 7*mm, "BuildSure AI | Decision-support prototype | Human verification required")
        canvas.drawRightString(w-14*mm, 7*mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


# ----------------------------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------------------------
def metric(label,value,note="",accent="blue"):
    allowed={"teal","blue","amber","purple","green","red"}
    accent=accent if accent in allowed else "blue"
    st.markdown(f'<div class="metric {accent}"><div class="metric-label">{html.escape(label)}</div><div class="metric-value">{html.escape(str(value))}</div><div class="metric-note">{html.escape(note)}</div></div>',unsafe_allow_html=True)


def heading(title,sub=None):
    st.markdown(f'<div class="kicker">{html.escape(title)}</div>',unsafe_allow_html=True)
    if sub: st.caption(sub)


def chart_style(fig,height=330):
    fig.update_layout(height=height,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#dce8f5",family="DM Sans"),margin=dict(l=10,r=10,t=35,b=10),legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="#263b56",zerolinecolor="#263b56"); fig.update_yaxes(gridcolor="#263b56",zerolinecolor="#263b56")
    return fig


def source_table(meta,validation):
    rows=[{"Source":SPECS[k][0],"Status":meta[k]["status"],"Rows":meta[k]["rows"],"File":Path(meta[k]["source"]).name if meta[k]["source"] else "—"} for k in SPECS]
    st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
    with st.expander("Detailed column validation"):
        st.dataframe(validation,width="stretch",hide_index=True)


def recommendations_panel(run,limit=5):
    sig=run["signals"]; eng=run["engine"]
    if sig.empty:
        st.info("No recommendations generated. Check source coverage before reading this as a low-risk result."); return
    if not eng["components"].empty:
        top=eng["components"].sort_values("Points of index",ascending=False).iloc[0]
        st.markdown(f'<div class="rec low"><div class="rec-meta">Largest contributor to the risk index</div><div class="rec-title">{html.escape(str(top["Component"]))} — {top["Points of index"]} of {fmt(eng["index"],"",0)} index points</div><div class="rec-step">{html.escape(str(top["Basis"]))}</div></div>',unsafe_allow_html=True)
    for _,x in sig.head(limit).iterrows():
        cls=str(x.Priority).lower() if str(x.Priority).lower() in ("high","medium","low") else "low"
        st.markdown(f'<div class="rec {cls}"><div class="rec-meta">{html.escape(str(x.Priority))} · {html.escape(str(x.Agent))}</div><div class="rec-title">{html.escape(str(x.Signal))}</div><div class="rec-step">Next step: {html.escape(str(x["Recommended next step"]))}</div></div>',unsafe_allow_html=True)
    if len(sig)>limit: st.caption(f"Showing top {limit} of {len(sig)} signals. The full list is in the Priority signals table.")


def performance_panel(run):
    log=run["log"]; colors_=["#68a5ff","#35c9b5","#48c78e","#ad8bff","#e9ad4e","#ef6974"]
    for i,(_,x) in enumerate(log.iterrows()):
        cov=float(x.get("Data coverage %",0) or 0); ok=x["Execution"]=="Completed"
        st.markdown(f'<div class="perf-row"><div class="perf-head"><span>{html.escape(str(x["Agent"]))} · {x["Signals"]} signal(s) · {x.get("Runtime ms",0)} ms</span><span style="color:{colors_[i%6]}">{cov:.0f}% data coverage{"" if ok else " · ERROR"}</span></div><div class="perf-track"><div class="perf-fill" style="width:{cov}%;background:{colors_[i%6]}"></div></div></div>',unsafe_allow_html=True)
    st.caption("Measured values only: data coverage = share of the agent's key fields found in the connected files. Accuracy or efficiency percentages are not invented.")


# ----------------------------------------------------------------------------------------------
# Sidebar and page frame
# ----------------------------------------------------------------------------------------------
st.sidebar.markdown("""
<div style="display:flex;align-items:center;gap:11px;padding:8px 2px 12px">
 <div style="width:42px;height:42px;border-radius:13px;background:linear-gradient(145deg,#1e9c94,#326da8);display:flex;align-items:center;justify-content:center;font-size:23px;box-shadow:0 8px 20px #0004">🏗️</div>
 <div><div style="font-family:'Space Grotesk';font-size:20px;font-weight:700;color:#f3f8ff;letter-spacing:-.4px">BuildSure <span style="color:#5ee2cf">AI</span></div>
 <div style="font-size:9px;letter-spacing:1.4px;color:#8fa8c2;font-weight:800">SAFETY INTELLIGENCE</div></div>
</div>
<div style="padding:7px 10px;border:1px solid #2b455f;border-radius:9px;background:#13263b;color:#9eb5cc;font-size:10px;letter-spacing:1px;font-weight:700">MILESTONE 04&nbsp; · &nbsp;REPORTING</div>
""", unsafe_allow_html=True)
st.sidebar.divider()
pages=["Executive Dashboard","Risk Intelligence","Trends & Forecast","Reporting Agent","Agent Orchestration","Data & Deployment"]
page=st.sidebar.radio("WORKSPACE",pages,label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("**DATA CONNECTIONS**")
with st.sidebar.expander("Upload / replace source CSVs",expanded=False):
    uploads=st.file_uploader("Select one or more M1–M3 CSV files",type=["csv"],accept_multiple_files=True,key="m4_uploads")
    st.caption("Recognised filenames: safety_analysis_history, milestone2_safety_history, milestone2_incident_log, milestone3_regulatory_register, milestone3_insurance_assessments, milestone3_rule_changelog.")
if PROTECTED and st.sidebar.button("Sign out"):
    st.session_state["m4_auth_ok"]=False; st.rerun()

uploads=uploads or []
data,meta=load_all(uploads); validation=validate(data); run=orchestrate(data); report=build_report(data,meta,run,validation)
engine=run["engine"]
connected=sum(meta[k]["status"] in {"Connected","Session upload"} for k in ["m1","m2h","m2i","m3r","m3a"])
now=datetime.now().strftime("%d %b %Y · %I:%M %p")
st.markdown(f'<div class="hero"><div class="eyebrow">MILESTONE 04 &nbsp;/&nbsp; INTEGRATED CONSTRUCTION SAFETY INTELLIGENCE</div><h1>Construction Risk Command Center</h1><p>Site observations, worker protection, regulatory review and insurance evidence from your M1–M3 records.</p><div style="margin-top:12px;color:#8af0df;font-size:11px;font-weight:800;letter-spacing:.6px">● {connected}/5 CORE SOURCES CONNECTED <span style="color:#8ea5bf;font-weight:500;margin-left:12px">{now}</span></div></div>',unsafe_allow_html=True)

page_descriptions = {
    "Executive Dashboard": ("01 / COMMAND CENTER", "LIVE SOURCE OVERVIEW"),
    "Risk Intelligence": ("02 / INTELLIGENCE ENGINE", "EVIDENCE-BASED PRIORITIES"),
    "Trends & Forecast": ("03 / ANALYTICS", "INCIDENT & COMPLIANCE TRENDS"),
    "Reporting Agent": ("04 / REPORTING WORKSPACE", "PDF REPORT GENERATION"),
    "Agent Orchestration": ("05 / AGENT OPERATIONS", "MULTI-AGENT WORKFLOW"),
    "Data & Deployment": ("06 / PLATFORM HEALTH", "SOURCE & DEPLOYMENT CHECKS"),
}

# ----------------------------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------------------------
if page=="Executive Dashboard":
    m1=run["results"].get("Site Risk Agent",{}); m2=run["results"].get("Safety Agent",{}); m3=run["results"].get("Compliance Agent",{}); ins=run["results"].get("Insurance Agent",{})
    heading("Executive snapshot","Milestone records are shown separately. Counts are not added across milestones.")
    cols=st.columns(5)
    vals=[("M1 site analyses",fmt(m1.get("records")),"M1 history records"),("M2 inspections",fmt(m2.get("inspections")),"M2 safety history"),("Open M2 alerts",fmt(m2.get("open_alerts")),"Awaiting human review"),("M3 reviews pending",fmt(m3.get("not_reviewed")),"Reviewer decisions"),("Insurance drafts",fmt(ins.get("draft_assessments")),"M3 assessment register")]
    for c,(a,b,d),accent in zip(cols,vals,["blue","teal","amber","purple","green"]):
        with c: metric(a,b,d,accent)
    t_over,t_act,t_src=st.tabs(["Overview","Priority actions","Source health"])
    with t_over:
        handled=sum((m2.get(k) or 0) for k in ("confirmed_alerts","dismissed_alerts","closed_alerts")) if m2.get("alerts") else None
        review_rate=pct(m3.get("reviewed"),m3.get("requirements"))
        evidence_rate=None if not m3.get("requirements") or m3.get("evidence_not_provided") is None else 100-pct(m3["evidence_not_provided"],m3["requirements"])
        idx=engine["index"]; idx_acc="green" if idx is not None and idx<25 else "amber" if idx is not None and idx<50 else "red"
        heading("Key indicators","Calculated only from connected records; unavailable inputs show as Not available.")
        k=st.columns(4)
        with k[0]: metric("Project Risk Index",fmt(idx,"/100",0),f"{engine['band']} · lower is better",idx_acc if idx is not None else "blue")
        with k[1]: metric("Review completion",fmt(review_rate,"%",0),"Requirements with a decision","teal")
        with k[2]: metric("Alert resolution",fmt(pct(handled,m2.get("alerts")),"%",0),"Confirmed, dismissed or closed","green")
        with k[3]: metric("Evidence coverage",fmt(evidence_rate,"%",0),"Requirements with evidence","purple")
        left,right=st.columns(2)
        with left:
            heading("M1 · Recorded risk levels")
            rc=col(data["m1"],["Risk Level","risk_level"])
            if rc:
                counts=data["m1"][rc].fillna("Unknown").astype(str).str.upper().value_counts().rename_axis("Risk level").reset_index(name="Records")
                st.plotly_chart(chart_style(px.bar(counts,x="Risk level",y="Records",color="Risk level",text="Records",color_discrete_map={"LOW":"#35b98b","MEDIUM":"#e8b34e","HIGH":"#ef6974","CRITICAL":"#bd3c4a","UNKNOWN":"#8294aa"}),300),width="stretch")
            else: st.info("Risk Level column not available in M1 source.")
        with right:
            heading("M2 · Alert review status")
            sc=col(data["m2i"],["Status","Review Status"])
            if sc:
                counts=data["m2i"][sc].fillna("Unknown").astype(str).value_counts().rename_axis("Status").reset_index(name="Alerts")
                st.plotly_chart(chart_style(px.pie(counts,names="Status",values="Alerts",hole=.62,color_discrete_sequence=["#e9ad4e","#48c78e","#68a5ff","#ef6974","#ad8bff"]),300),width="stretch")
            else: st.info("M2 incident log or Status column is unavailable.")
    with t_act:
        heading("Executive recommendations")
        recommendations_panel(run)
        heading("All priority signals","Evidence-based findings generated from the connected milestone records.")
        if run["signals"].empty: st.info("No signals generated. Check source coverage and column validation before interpreting this as a low-risk result.")
        else:
            st.dataframe(run["signals"],width="stretch",hide_index=True,column_config={"Priority":st.column_config.TextColumn("Priority",help="Triage label, not a formal risk rating."),"Evidence":st.column_config.TextColumn("Evidence",width="large"),"Recommended next step":st.column_config.TextColumn("Recommended next step",width="large")})
    with t_src:
        heading("Connected source health")
        source_table(meta,validation)

elif page=="Risk Intelligence":
    heading("Construction Risk Intelligence Engine","Agent findings combined into an evidence-linked action queue.")
    sig=run["signals"]
    t1,t2,t3,t4=st.tabs(["Signals","Risk index","Insurance exposure","Agent evidence"])
    with t1:
        if sig.empty: st.info("No action signals available. Connect source files and verify required columns.")
        else:
            a,b,c=st.columns(3)
            with a: metric("High-priority signals",int((sig.Priority=="High").sum()),"Prompt human review","red")
            with b: metric("Medium-priority signals",int((sig.Priority=="Medium").sum()),"Planned follow-up","amber")
            with c: metric("Total action signals",len(sig),"Across available agents","purple")
            st.dataframe(sig,width="stretch",hide_index=True)
            counts=sig.groupby(["Agent","Priority"]).size().reset_index(name="Signals")
            st.plotly_chart(chart_style(px.bar(counts,x="Agent",y="Signals",color="Priority",barmode="stack",text="Signals",color_discrete_map={"High":"#ef6974","Medium":"#e9ad4e","Low":"#48c78e"}),320),width="stretch")
        st.warning("Priority is a triage aid based on recorded source fields. It is not a legal finding, engineering assessment or insurance decision. A responsible person must verify each signal.")
    with t2:
        g,t=st.columns([2,3])
        with g:
            if engine["index"] is None: st.info("Project Risk Index needs at least one agent with usable data.")
            else:
                fig=go.Figure(go.Indicator(mode="gauge+number",value=round(engine["index"],1),number={"suffix":"/100"},title={"text":f"Project Risk Index · {engine['band']}"},
                    gauge={"axis":{"range":[0,100]},"bar":{"color":"#5ee2cf"},"steps":[{"range":[0,25],"color":"#1f5a47"},{"range":[25,50],"color":"#6a5a2a"},{"range":[50,75],"color":"#7a4a2a"},{"range":[75,100],"color":"#7a2f38"}]}))
                st.plotly_chart(chart_style(fig,280),width="stretch")
        with t:
            st.markdown("**How the index is calculated**")
            st.caption("Each agent with usable data contributes an equally weighted 0–100% concern share. Agents with no data are excluded, not counted as zero. Lower is better. It is a triage aid, not an insurer score.")
            st.dataframe(engine["components"],width="stretch",hide_index=True)
    with t3:
        st.caption("Evidence readiness of the M3 insurance assessments. No premiums, insurer scores or claim probabilities are calculated.")
        ins=run["results"].get("Insurance Agent",{}); adf=data["m3a"]
        if adf.empty: st.info("Insurance assessments are not connected.")
        else:
            e1,e2,e3,e4=st.columns(4)
            with e1: metric("Assessments",fmt(ins.get("assessments")),"Records in register","blue")
            with e2: metric("Draft / pending",fmt(ins.get("draft_assessments")),"Need review","amber")
            with e3: metric("Reviewed",fmt(ins.get("reviewed_assessments")),"Review completed","green")
            with e4: metric("With missing information",fmt(ins.get("records_with_missing_information")),"Evidence gaps","red")
            cl,cr=st.columns(2)
            sc=col(adf,["Review Status","Status"])
            with cl:
                if sc:
                    cnt=insurance_state(adf[sc]).value_counts().rename_axis("Review state").reset_index(name="Assessments")
                    st.plotly_chart(chart_style(px.bar(cnt,x="Review state",y="Assessments",color="Review state",text="Assessments",color_discrete_map={"Draft":"#e9ad4e","Reviewed":"#48c78e","Other":"#8294aa"}),290),width="stretch")
            with cr:
                cat=col(adf,["Risk Category","Category","Hazard Type","Hazard","Exposure Level","Exposure","Risk Level"])
                if cat:
                    cnt=adf[cat].fillna("Unknown").astype(str).value_counts().head(10).rename_axis(cat).reset_index(name="Assessments")
                    st.plotly_chart(chart_style(px.bar(cnt,x="Assessments",y=cat,orientation="h",text="Assessments",color_discrete_sequence=["#80adff"]),290),width="stretch")
                else: st.info("No category / exposure column found in the assessment register.")
    with t4:
        for name,summary in run["results"].items():
            with st.expander(name): st.json(summary if summary else {"status":"No source data available"})

elif page=="Trends & Forecast":
    heading("Trends & forecast", "Time-based charts are used when source dates are available. Otherwise, the page shows factual record summaries—never fabricated timelines.")
    t1,t2,t3=st.tabs(["Incident analytics","Compliance trend","Risk forecast (indicative)"])
    with t1:
        alerts=data["m2i"]
        inc=incident_daily(alerts)
        status_col=col(alerts,["Status","Review Status"])
        severity_col=col(alerts,["Severity","Priority"])
        if alerts.empty:
            st.info("M2 incident log is not connected. Connect milestone2_incident_log.csv to view incident analytics.")
        else:
            a,b,c=st.columns(3)
            with a: metric("Alert records",fmt(len(alerts)),"M2 incident log","blue")
            with b:
                open_count=int(alert_state(alerts[status_col]).eq("Open").sum()) if status_col else None
                metric("Open alerts",fmt(open_count),"Based on recorded status","amber")
            with c: metric("Date coverage",fmt(int(inc.Date.nunique()) if inc is not None else 0),"Distinct dates parsed","teal")
            if inc is not None:
                st.plotly_chart(chart_style(px.bar(inc,x="Date",y="Alerts",color="State",barmode="stack",color_discrete_map={"Open":"#e9ad4e","Confirmed":"#ef6974","Dismissed":"#8294aa","Closed":"#48c78e","Other":"#ad8bff"}),340),width="stretch")
                st.caption("Daily alert records grouped by the date stored in the M2 incident log.")
            else:
                st.warning("No usable date values were found in the M2 incident log. Showing record distributions instead of a timeline.")
            left,right=st.columns(2)
            with left:
                if status_col:
                    status_counts=alerts[status_col].fillna("Not recorded").astype(str).value_counts().rename_axis("Recorded status").reset_index(name="Records")
                    st.plotly_chart(chart_style(px.bar(status_counts,x="Recorded status",y="Records",text="Records",color_discrete_sequence=["#e9ad4e"]),270),width="stretch")
                else: st.info("No status column found in the incident log.")
            with right:
                if severity_col:
                    sev=alerts[severity_col].fillna("Not recorded").astype(str).value_counts().rename_axis("Recorded severity").reset_index(name="Records")
                    st.plotly_chart(chart_style(px.bar(sev,x="Recorded severity",y="Records",text="Records",color_discrete_sequence=["#ef6974"]),270),width="stretch")
                else: st.info("No severity column found in the incident log.")
            st.caption("Alerts are AI-generated observations. They are not confirmed incidents unless a reviewer records that decision.")
    with t2:
        st.caption("Reviewer decisions and evidence status from the M3 regulatory register. A dated cumulative trend is shown only when review dates exist.")
        reg=data["m3r"]
        cc=compliance_cumulative(reg)
        if reg.empty:
            st.info("M3 regulatory register is not connected. Connect milestone3_regulatory_register.csv to view compliance status.")
        else:
            dc=col(reg,["Reviewer Decision","Decision"])
            ec=col(reg,["Evidence Status","Evidence"])
            done=0
            if dc:
                dec=reg[dc].fillna("").astype(str).str.strip().str.lower()
                done=int((~(dec.isin(["not reviewed","pending",""])|dec.str.contains("await|unreviewed"))).sum())
            x,y,z=st.columns(3)
            with x: metric("Requirements",fmt(len(reg)),"Rows in M3 register","blue")
            with y: metric("Reviewed",fmt(done),"Recorded reviewer decisions","green")
            with z: metric("Awaiting review",fmt(max(len(reg)-done,0)),"Not yet marked reviewed","amber")
            if cc is not None:
                fig=px.line(cc,x="Date",y="Review completion %",markers=True,color_discrete_sequence=["#5ee2cf"]); fig.update_yaxes(range=[0,100])
                st.plotly_chart(chart_style(fig,320),width="stretch")
            else:
                st.warning("No usable review dates are available. The register does not contain enough dated decisions for a timeline; the charts below show the actual current status.")
            left,right=st.columns(2)
            with left:
                if dc:
                    decisions=reg[dc].fillna("Not recorded").astype(str).value_counts().rename_axis("Reviewer decision").reset_index(name="Requirements")
                    st.plotly_chart(chart_style(px.bar(decisions,x="Reviewer decision",y="Requirements",text="Requirements",color_discrete_sequence=["#ad8bff"]),270),width="stretch")
                else: st.info("No reviewer-decision column found.")
            with right:
                if ec:
                    evidence=reg[ec].fillna("Not recorded").astype(str).value_counts().rename_axis("Evidence status").reset_index(name="Requirements")
                    st.plotly_chart(chart_style(px.bar(evidence,x="Evidence status",y="Requirements",text="Requirements",color_discrete_sequence=["#68a5ff"]),270),width="stretch")
                else: st.info("No evidence-status column found.")
            st.caption("These are workflow statuses, not a legal certification or a declaration of compliance.")
    with t3:
        st.caption("Uses M1 recorded risk categories (Low=1, Medium=2, High=3, Critical=4). The 7-day line is an indicative trend only—not an incident prediction.")
        m1=data["m1"]
        ser=severity_series(m1); fc=forecast_series(ser)
        if m1.empty:
            st.info("M1 site-risk history is not connected. Connect safety_analysis_history.csv to view risk analytics.")
        else:
            risk_col=col(m1,["Risk Level","risk_level"])
            if risk_col:
                risk_counts=m1[risk_col].fillna("Not recorded").astype(str).str.title().value_counts().rename_axis("Recorded risk level").reset_index(name="Records")
                st.plotly_chart(chart_style(px.bar(risk_counts,x="Recorded risk level",y="Records",text="Records",color="Recorded risk level",color_discrete_map={"Low":"#48c78e","Medium":"#e9ad4e","High":"#ef6974","Critical":"#c64c78","Not Recorded":"#8294aa"}),290),width="stretch")
            else:
                st.warning("The M1 file is connected, but no Risk Level column was found.")
            if ser is not None and len(ser):
                st.markdown("**Recorded daily risk trend**")
                st.plotly_chart(chart_style(px.line(ser.rename("Daily mean risk level").reset_index().rename(columns={"d":"Date"}),x="Date",y="Daily mean risk level",markers=True,color_discrete_sequence=["#68a5ff"]),300),width="stretch")
            if fc is None:
                days=len(ser) if ser is not None else 0
                st.info(f"A 7-day indicative trend is unavailable: at least 5 distinct dated M1 records are required; {days} distinct day(s) were found. The risk-level distribution above is still based on your actual M1 records.")
            else:
                fdf,slope=fc
                fig=go.Figure()
                fig.add_trace(go.Scatter(x=ser.index,y=ser.values,mode="lines+markers",name="Recorded daily mean",line=dict(color="#68a5ff")))
                fig.add_trace(go.Scatter(x=fdf.Date,y=fdf.Upper,mode="lines",line=dict(width=0),showlegend=False,hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=fdf.Date,y=fdf.Lower,mode="lines",line=dict(width=0),fill="tonexty",fillcolor="rgba(94,226,207,.15)",name="Approximate trend range"))
                fig.add_trace(go.Scatter(x=fdf.Date,y=fdf.Forecast,mode="lines+markers",name="Indicative 7-day trend",line=dict(color="#5ee2cf",dash="dash")))
                fig.update_yaxes(range=[0.8,4.2],title="Risk level (1–4)",tickvals=[1,2,3,4],ticktext=["Low","Medium","High","Critical"])
                st.plotly_chart(chart_style(fig,360),width="stretch")
                direction="rising" if slope>0.02 else "falling" if slope<-0.02 else "broadly flat"
                st.info(f"Recorded risk levels are {direction} (slope {slope:+.3f} level/day), based on {len(ser)} distinct dated day(s). This simple linear extension is indicative only and should not be used as a safety decision.")

elif page=="Reporting Agent":
    heading("Reporting Agent", "Generate polished, downloadable PDF reports from the currently connected M1-M3 records.")
    report_types=["Consolidated Project Report", "Daily Site Safety Report", "Executive Risk Summary", "Compliance Status Report", "Insurance Evidence Report"]
    selected_report=st.selectbox("Choose report", report_types, key="m4_pdf_report_type")
    descriptions={
        "Consolidated Project Report":"Combines M1 site risk, M2 safety and alerts, M3 regulatory and insurance records, risk index, priority signals and validation.",
        "Daily Site Safety Report":"Focuses on M1 site observations, M2 PPE inspections and M2 alert review records.",
        "Executive Risk Summary":"Presents executive indicators, the risk index, evidence-backed recommendations, source validation and limitations.",
        "Compliance Status Report":"Shows the M3 regulatory register, evidence status and reviewer decisions as currently recorded.",
        "Insurance Evidence Report":"Shows the M3 insurance assessment records and missing information for human review.",
    }
    st.markdown(f'<div class="panel"><div class="eyebrow">PDF REPORT BUILDER</div><h3 style="margin:0">{html.escape(selected_report)}</h3><p class="smallmuted">{html.escape(descriptions[selected_report])}</p><p class="smallmuted">Generated from current session data. No source CSV is modified.</p></div>',unsafe_allow_html=True)
    if st.button("Generate PDF report",type="primary",width="stretch",key="m4_gen_pdf"):
        try:
            with st.spinner("Building PDF..."):
                st.session_state["m4_pdf"]=(selected_report,build_pdf_report(selected_report,data,meta,run,validation),datetime.now())
        except Exception as e:
            st.session_state.pop("m4_pdf",None)
            st.error(f"PDF generation failed: {e}")
            st.info("Install the packages listed in requirements_milestone4.txt, then restart the dashboard.")
    cached=st.session_state.get("m4_pdf")
    if cached and cached[0]==selected_report:
        safe_name=re.sub(r"[^A-Za-z0-9]+","_",selected_report).strip("_")
        st.download_button("Download PDF report",cached[1],file_name=f"BuildSure_{safe_name}_{cached[2]:%Y%m%d_%H%M%S}.pdf",mime="application/pdf",type="primary",width="stretch")
        st.success(f"PDF is ready · {len(cached[1]):,} bytes · generated {cached[2]:%H:%M:%S}")
    with st.expander("Preview: executive report content"):
        st.markdown(report)
    heading("Supporting data exports", "CSV files are available as optional working exports; PDF is the primary report deliverable.")
    left,right=st.columns(2)
    with left:
        st.download_button("Priority signals (.csv)",run["signals"].to_csv(index=False).encode("utf-8-sig"),file_name="milestone4_priority_signals.csv",mime="text/csv",width="stretch",disabled=run["signals"].empty)
    with right:
        st.download_button("Source validation (.csv)",validation.to_csv(index=False).encode("utf-8-sig"),file_name="milestone4_source_validation.csv",mime="text/csv",width="stretch")

elif page=="Agent Orchestration":
    heading("Agent orchestration","A visible, auditable sequence from milestone evidence to executive reporting.")
    t1,t2,t3=st.tabs(["Workflow","Collaboration","Performance & log"])
    with t1:
        stages=[("01","M1 SOURCE","Site Risk Agent","Risk-level distribution and latest recorded site risk"),("02","M2 SOURCES","Safety Agent","PPE observations, alert severity and review status"),("03","M3 REGISTER","Compliance Agent","Evidence status and reviewer decisions"),("04","M3 REGISTER","Insurance Agent","Assessment workflow and missing information"),("05","AGENT OUTPUTS","Intelligence Engine","Combines agent outputs into the risk index and cross-agent signals"),("06","ENGINE OUTPUTS","Reporting Agent","Executive report, validation and exports")]
        stage_colors=["#68a5ff","#35c9b5","#e9ad4e","#ad8bff","#ef6974","#48c78e"]
        for i,(n,source,agent,out) in enumerate(stages):
            left,right=st.columns([1,9])
            stage_color=stage_colors[i]
            with left:
                st.markdown(f'<div style="background:{stage_color}18;border:1px solid {stage_color}88;border-radius:12px;padding:14px;text-align:center;color:{stage_color};font-weight:800">{n}</div>',unsafe_allow_html=True)
            with right: st.markdown(f'<div class="agent-step"><div class="eyebrow">{source}</div><div class="agent-step-title">{agent}</div><div class="agent-step-desc">{out}</div></div>',unsafe_allow_html=True)
            if i<len(stages)-1: st.markdown('<div style="margin:-10px 0 0 28px;color:#5a7896">↓</div>',unsafe_allow_html=True)
        st.info("Agents read defined CSV sources and produce traceable findings. M4 does not edit M1–M3 source records or autonomously close alerts / compliance reviews.")
    with t2:
        heading("Agent collaboration monitor","Information handed between agents in the latest run.")
        st.dataframe(run["handoffs"],width="stretch",hide_index=True)
    with t3:
        heading("Agent performance overview")
        performance_panel(run)
        heading("Latest orchestration execution")
        st.dataframe(run["log"],width="stretch",hide_index=True)
        st.caption(f"Runtime: {run['seconds']:.3f} seconds · Executed locally at {run['executed_at']} (cached until the source data changes)")

elif page=="Data & Deployment":
    heading("Data & deployment","Place source files beside this app, inside a project subfolder, or upload them for this session.")
    t1,t2,t3=st.tabs(["Data connections","Deployment readiness","Deployment package"])
    with t1:
        source_table(meta,validation)
        st.markdown("#### Recommended project folder")
        st.code("Risk_analysis/\n├── milestone4_dashboardnew.py\n├── requirements_milestone4.txt\n├── Dockerfile\n├── safety_analysis_history.csv\n├── milestone2_safety_history.csv\n├── milestone2_incident_log.csv\n├── milestone3_regulatory_register.csv\n└── milestone3_insurance_assessments.csv",language="text")
        st.caption("The optional milestone3_rule_changelog.csv can also be connected. M4 never overwrites source CSV files.")
    with t2:
        required=["m1","m2h","m2i","m3r","m3a"]
        all_connected=all(meta[k]["status"] in {"Connected","Session upload"} for k in required)
        all_valid=all((validation.loc[validation.Source==SPECS[k][0],"Validation"].iloc[0]=="Ready") for k in required if any(validation.Source==SPECS[k][0]))
        checks=[("All five core source files connected",all_connected),("Required key columns validated",all_valid),("Source milestone files are read-only",True),("Human review retained for alerts and compliance",True),("No external AI API key required",True),("Container package provided (Dockerfile + health check)",True),("Access control enabled (set BUILDSURE_PASSWORD)",PROTECTED)]
        for label,ok in checks: st.markdown(f"{'🟢' if ok else '🟠'} **{label}** — {'Ready' if ok else 'Action required'}")
    with t3:
        d1,d2,d3=st.columns(3)
        with d1: st.download_button("Dockerfile",DOCKERFILE,file_name="Dockerfile",mime="text/plain",width="stretch")
        with d2: st.download_button("requirements_milestone4.txt",REQS,file_name="requirements_milestone4.txt",mime="text/plain",width="stretch")
        with d3: st.download_button("Deployment guide (.txt)",DEPLOY_GUIDE,file_name="DEPLOYMENT_GUIDE.txt",mime="text/plain",width="stretch")
        with st.expander("Dockerfile"): st.code(DOCKERFILE,language="docker")
        with st.expander("Deployment guide"): st.code(DEPLOY_GUIDE,language="text")

st.divider()
st.caption("BuildSure AI · Milestone 4 — Reporting Intelligence & Enterprise Deployment · Decision-support prototype · Human verification required")
