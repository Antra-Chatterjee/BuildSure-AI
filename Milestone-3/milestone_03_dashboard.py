"""
BuildSure AI | Milestone 3 - Compliance & Insurance Intelligence (v3)

Pages: Overview, Compliance Agent, Regulatory Workflow, Insurance Agent, Reports.
Needs in the same folder: m2_connector.py, ai_reports.py

Principles (stated once here and once on screen):
- Every chart is drawn from real Milestone 2 records or the regulatory register.
- No legal rules are invented; requirements come from a person or an imported CSV.
- The insurance risk assessment is a transparent prototype indicator built from incident
  evidence (formula shown on screen). It is not an insurer rating, premium, claim
  probability or claim decision.
"""

from html import escape
from pathlib import Path
from datetime import datetime, date
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from m2_connector import locate, prepare_incidents, column_check
from ai_reports import render_ai_report_page

st.set_page_config(page_title="BuildSure AI | Milestone 3", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

# `use_container_width` is deprecated in newer Streamlit; pick the right keyword once.
try:
    _ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:
    _ST_VER = (0, 0)
STRETCH = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

BASE_DIR = Path(__file__).resolve().parent
THEME_TOML = ('[theme]\nbase = "dark"\nprimaryColor = "#3B82F6"\nbackgroundColor = "#0B1426"\n'
              'secondaryBackgroundColor = "#111C31"\ntextColor = "#E6EDF7"\n')
try:
    _cfg = BASE_DIR / ".streamlit" / "config.toml"
    if not _cfg.exists():
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(THEME_TOML)
        st.session_state["theme_new"] = True
except Exception:
    pass
HISTORY_FILE = locate("history")
INCIDENT_FILE = locate("incidents")
UPLOAD_HISTORY = BASE_DIR / "milestone2_safety_history.csv"
UPLOAD_INCIDENTS = BASE_DIR / "milestone2_incident_log.csv"
RULES_FILE = BASE_DIR / "milestone3_regulatory_register.csv"
RULES_LOG_FILE = BASE_DIR / "milestone3_rule_changelog.csv"
ASSESSMENTS_FILE = BASE_DIR / "milestone3_insurance_assessments.csv"

OPEN_STATUSES = {"open", "pending", "unresolved", "draft"}
CONFIRMED_STATUSES = {"confirmed", "verified", "reviewed"}
EVIDENCE_STATUSES = ["Not provided", "Pending review", "Evidence uploaded", "Verified by reviewer"]
DECISIONS = ["Not reviewed", "Verified compliant", "Verified non-compliant", "Not applicable"]
RULE_COLUMNS = ["Rule ID", "Category", "Requirement", "Authority / Reference", "Jurisdiction",
                "Evidence Required", "Linked Evidence", "Evidence Status",
                "Reviewer Decision", "Reviewer", "Review Date", "Reviewer Notes",
                "Source URL", "Reference Status", "Applicability Notes"]

# ----------------------------- INDIA REFERENCE LIBRARY -----------------------------
# Legal reference topics, not automatic findings. Verify against the official text before the demo.
OSH_URL = "https://www.indiacode.nic.in/bitstream/123456789/22041/1/a2020-37.pdf"
OSH_ACT = "Occupational Safety, Health and Working Conditions Code, 2020 (Act 37 of 2020)"
IN_FORCE = "Enacted; in force from 21 November 2025"


def _ref(rid, category, requirement, section, jurisdiction, evidence, notes, status=IN_FORCE):
    return {"Rule ID": rid, "Category": category, "Requirement": requirement,
            "Authority / Reference": f"{OSH_ACT}, {section}",
            "Jurisdiction": f"India - Central OSH Code; {jurisdiction}",
            "Evidence Required": evidence, "Linked Evidence": "", "Evidence Status": "Not provided",
            "Reviewer Decision": "Not reviewed", "Reviewer": "", "Review Date": "", "Reviewer Notes": "",
            "Source URL": OSH_URL, "Reference Status": status, "Applicability Notes": notes}


INDIA_REGULATORY_REFERENCES = [
    _ref("IND-OSH-006", "Employer safety duties",
         "Review whether the employer has identified workplace hazards and maintained a safe working environment, safe systems of work, information, instruction, training and supervision for construction work.",
         "Section 6(1) and applicable parts of Section 6(2)",
         "appropriate Government and establishment coverage must be confirmed",
         "Site risk assessment, method statements, toolbox-talk/training records, supervision records, hazard register and corrective-action records",
         "Section 6 sets employer duties. Confirm the exact subsection, establishment coverage, applicable standards and relevant Central/State rules before recording a legal conclusion."),
    _ref("IND-OSH-009", "Design and engineering safety",
         "Check whether the duties relevant to architects, project engineers and designers have been considered for the design and construction work.",
         "Section 9", "role and project applicability to be confirmed",
         "Approved drawings, design risk assessments, engineering reviews, design-change records and safety-related design communications",
         "Use only where the relevant architect, project engineer or designer duties apply. This app does not infer design compliance from PPE images."),
    _ref("IND-OSH-010", "Accident reporting",
         "Check whether reportable accidents are recorded and notified to the prescribed authority in the prescribed manner and time.",
         "Section 10", "prescribed authority, form and timelines to be checked",
         "Accident register, incident investigation report, notification/acknowledgement and corrective-action record, where applicable",
         "Do not treat a model-generated PPE alert as an accident. Confirm that an actual reportable accident occurred and check the current prescribed reporting requirements."),
    _ref("IND-OSH-011", "Dangerous occurrence reporting",
         "Check whether any prescribed dangerous occurrence has been recorded and notified to the prescribed authority, where applicable.",
         "Section 11", "prescribed occurrences and notification process to be checked",
         "Dangerous-occurrence register, investigation report, notification/acknowledgement and corrective-action evidence, where applicable",
         "A visual PPE alert alone is not proof of a dangerous occurrence. Check the prescribed definition and reporting rules."),
    _ref("IND-OSH-018", "Occupational safety standards",
         "Identify the occupational safety and health standards declared under the Code that apply to the work, and check the site's arrangements against those standards.",
         "Section 18, read with Section 6(1)(b)", "applicable standards and appropriate Government to be confirmed",
         "Applicable standard/rule register, task-specific risk assessments, inspection records, PPE issue/training records and work method documents",
         "The Code does not make every PPE item universally mandatory for every task through this section alone. Verify the applicable standard/rule and task before assessing helmet, vest, footwear, eye or electrical protection.",
         status="Enacted; standard-specific applicability requires verification"),
    _ref("IND-OSH-022", "Safety committee and safety officers",
         "Check whether a Safety Committee is required by an order of the appropriate Government and whether safety officers are required for the establishment. The Code specifies a threshold for building or other construction work where 250 or more workers are ordinarily employed.",
         "Section 22", "appropriate Government orders and prescribed qualifications/duties must be checked",
         "Worker headcount, applicable government order, Safety Committee constitution/minutes and safety-officer appointment/qualification records, where required",
         "Do not mark as non-compliant without checking ordinary worker count, the appropriate Government's orders and the prescribed requirements."),
    _ref("IND-OSH-023", "Health, safety and working conditions",
         "Review the prescribed health, safety and working conditions relevant to the establishment, including applicable arrangements for cleanliness, ventilation, dust/fumes, drinking water, space, lighting and sanitation.",
         "Section 23", "prescribed Central/State requirements and establishment coverage to be checked",
         "Housekeeping inspections, drinking-water records, ventilation/dust-control checks, lighting checks, sanitation records and site inspection reports",
         "Section 23 refers to conditions as prescribed by the Central Government. Verify the applicable rules and any State-specific requirements before a compliance decision."),
    _ref("IND-OSH-024", "Worker welfare and first aid",
         "Check the welfare facilities prescribed for the establishment, including adequate first-aid boxes/cupboards and any applicable ambulance-room requirement. Section 24 includes an ambulance-room provision for building or other construction work where more than 500 workers are ordinarily employed.",
         "Section 24", "prescribed rules and establishment applicability to be checked",
         "First-aid inventory and inspection log, trained first-aid personnel records, emergency response plan and ambulance-room evidence where the threshold applies",
         "The more-than-500-worker ambulance-room threshold is specific to the statutory text; verify prescribed details and do not infer applicability without a reliable worker count."),
]

INDIA_LEGAL_SOURCES = [
    ("Occupational Safety, Health and Working Conditions Code, 2020 - India Code", OSH_URL),
    ("Ministry of Labour and Employment - Labour Codes and 2026 Central Rules",
     "https://www.labour.gov.in/offerings/schemes-and-services/details/labour-codes-gzNzQzMtQWa"),
    ("Gazette notification S.O. 5321(E), 21 November 2025 - OSH Code commencement",
     "https://clc.gov.in/clc/sites/default/files/mygov_17638774221.pdf"),
]

# ----------------------------- PALETTE & STYLE -----------------------------
C = {"ink": "#E6EDF7", "steel": "#3B82F6", "teal": "#14A39A", "yellow": "#F5B301", "red": "#EF4444",
     "green": "#22C55E", "slate": "#64748B", "light": "#475569", "orange": "#F59E0B"}
SEV_COLORS = {"Low": C["green"], "Medium": C["yellow"], "High": C["red"], "Critical": "#B91C1C", "Unknown": C["light"]}
DECISION_COLORS = {"Verified compliant": C["green"], "Verified non-compliant": C["red"],
                   "Not reviewed": C["slate"], "Not applicable": C["light"]}
PRIORITY_COLORS = {"High": C["red"], "Medium": C["yellow"], "Info": C["steel"]}
PRIORITY_ICON = {"High": "🔴 High", "Medium": "🟠 Medium", "Info": "🔵 Info"}
AREA_ICON = {"PPE compliance": "🛡️", "Hard hats": "🪖", "Safety vests": "🦺", "Inspections": "🔎", "Incident alerts": "🚧",
             "Regulatory register": "📋", "Data quality": "🗂️"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {--bg:#0B1426; --panel:#111C31; --panel2:#16233B; --line:#1F2E4A; --text:#E6EDF7; --muted:#8FA0BA;}
.stApp {background:var(--bg); color:var(--text); font-family:'Inter','Segoe UI',sans-serif;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1500px; padding-top:2.6rem; padding-bottom:2.5rem;}
h1,h2,h3,h4,h5 {color:#fff; font-family:'Inter',sans-serif; letter-spacing:-.2px;}
.stMarkdown, .stMarkdown p, .stMarkdown li, label {color:var(--text);}
[data-testid="stCaptionContainer"], .stCaption {color:var(--muted)!important;}
[data-testid="stSidebar"] {background:#0F1A2E; border-right:1px solid var(--line);}
[data-testid="stSidebar"] * {color:#DCE6F5;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {background:transparent; border-radius:10px; padding:10px 12px; margin:2px 0; transition:all .15s ease;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#16233B;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:#1B2A47; box-shadow:inset 3px 0 0 #3B82F6;}
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {display:none;}
.brand {font-weight:800; font-size:1.5rem; color:#fff; letter-spacing:-.6px; padding:8px 3px 2px;}
.brand i {display:inline-block; width:13px; height:13px; background:#14A39A; margin-right:10px; border-radius:4px; transform:rotate(45deg);}
.side-status {font-size:.78rem; font-weight:600; padding:8px 11px; border-radius:9px; background:#16233B; border:1px solid var(--line);}
.side-ok {color:#4ADE80!important;} .side-warn {color:#FBBF24!important;} .side-bad {color:#F87171!important;}
.page-title {font-size:1.7rem; font-weight:700; color:#fff; letter-spacing:-.5px; line-height:1.2;}
.page-sub {color:var(--muted); font-size:.95rem; margin:3px 0 14px;}
.kpi {background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px 18px; min-height:112px; position:relative;}
.kpi-label {color:#C2CEE0; font-size:.73rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;}
.kpi-value {font-size:2.3rem; font-weight:700; color:#fff; line-height:1.15; margin-top:8px;}
.kpi-sub {color:var(--muted); font-size:.78rem; margin-top:4px;}
.kpi-badge {position:absolute; right:14px; top:14px; font-size:.66rem; font-weight:700; letter-spacing:.06em; padding:3px 8px; border-radius:6px; background:rgba(59,130,246,.2); color:#7FB0FF;}
.kpi.tone-blue {background:linear-gradient(180deg,rgba(59,130,246,.22),rgba(59,130,246,.07)); border-color:rgba(59,130,246,.42);}
.kpi.tone-blue .kpi-value {color:#4C94FF;}
.kpi.tone-alert {background:rgba(245,158,11,.08); border-color:#B7791F;}
.kpi.tone-alert .kpi-value {color:#F59E0B;} .kpi.tone-alert .kpi-badge {background:rgba(245,158,11,.22); color:#F59E0B;}
div[data-testid="stVerticalBlockBorderWrapper"] {background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:none;}
.panel-title {font-weight:700; color:#C9D5E8; font-size:.78rem; letter-spacing:.06em; text-transform:uppercase; margin-bottom:8px;}
.sec {font-size:1.05rem; font-weight:700; color:#fff; margin:.9rem 0 .15rem;}
.sec-sub {color:var(--muted); font-size:.85rem; margin-bottom:.65rem;}
.quick-card {background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:14px; min-height:102px;}
.quick-icon {font-size:1.3rem; margin-bottom:6px;} .quick-title {color:#fff; font-weight:600; font-size:.88rem;} .quick-desc {color:var(--muted); font-size:.75rem; margin-top:3px;}
.activity-row {padding:9px 0; border-bottom:1px solid var(--line); font-size:.82rem; color:#C2CEE0;}
.activity-row:last-child {border-bottom:0;}
.progress-track {height:8px; background:#1F2E4A; border-radius:99px; overflow:hidden; margin:8px 0 5px;}
.progress-fill {height:100%; background:linear-gradient(90deg,#3B82F6,#14A39A); border-radius:99px;}
.theme-grid {display:grid; grid-template-columns:1fr 1fr; gap:16px 28px;}
.theme {display:flex; gap:12px; align-items:flex-start;}
.theme-icon {width:42px; height:42px; min-width:42px; border-radius:10px; background:#1A2845; display:flex; align-items:center; justify-content:center; font-size:1.2rem;}
.theme-title {font-weight:700; color:#fff; font-size:.82rem; letter-spacing:.05em; text-transform:uppercase;}
.theme-desc {color:var(--muted); font-size:.82rem; margin-top:2px;}
.prio {font-size:.62rem; font-weight:700; padding:2px 6px; border-radius:5px; margin-left:8px; vertical-align:middle; letter-spacing:.05em;}
.prio-high {background:rgba(239,68,68,.2); color:#F87171;} .prio-medium {background:rgba(245,158,11,.2); color:#FBBF24;} .prio-info {background:rgba(59,130,246,.2); color:#7FB0FF;}
.stButton>button, .stDownloadButton>button {border-radius:10px; font-weight:600; background:#16233B; border:1px solid #243654; color:#E6EDF7;}
.stButton>button:hover, .stDownloadButton>button:hover {border-color:#3B82F6; color:#fff;}
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"], button[data-testid="stBaseButton-primary"] {background:#3B82F6; border-color:#3B82F6; color:#fff;}
[data-testid="stDataFrame"] {border:1px solid var(--line); border-radius:10px; overflow:hidden;}
[data-testid="stExpander"] {border:1px solid var(--line); border-radius:12px; background:var(--panel);}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# ----------------------------- UI HELPERS -----------------------------
def kpi(label, value, sub="", accent=None, tone="", badge=""):
    b = f'<span class="kpi-badge">{escape(str(badge))}</span>' if badge else ""
    st.markdown(f'<div class="kpi tone-{tone}">{b}<div class="kpi-label">{escape(str(label))}</div>'
                f'<div class="kpi-value">{escape(str(value))}</div><div class="kpi-sub">{escape(str(sub))}</div></div>',
                unsafe_allow_html=True)


def head(title, sub=""):
    st.markdown(f'<div class="sec">{escape(title)}</div>' + (f'<div class="sec-sub">{escape(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


def page_header(title, sub=""):
    left, right = st.columns([5, 1.4])
    with left:
        st.markdown(f'<div class="page-title">{escape(title)}</div><div class="page-sub">{escape(sub)}</div>', unsafe_allow_html=True)
    with right:
        st.download_button("⬇ Export report", make_compliance_report(history, incidents, rules, findings_df),
                           "milestone3_compliance_report.md", "text/markdown", type="primary", key="export_report", **STRETCH)


def panel(title):
    st.markdown(f'<div class="panel-title">{escape(title)}</div>', unsafe_allow_html=True)


def style(fig, h=300, legend=True):
    t = fig.layout.title.text
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=46, b=70 if legend else 24), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#C2CEE0"),
                      title=dict(text=t.upper() if t else t, x=0, xanchor="left", font=dict(family="Inter, sans-serif", size=12, color="#C9D5E8")),
                      showlegend=legend, legend=dict(orientation="h", y=-0.38, x=0, font=dict(color="#C2CEE0")))
    fig.update_xaxes(showgrid=False, linecolor="#243654", tickfont=dict(color="#8FA0BA"))
    fig.update_yaxes(gridcolor="#1F2E4A", zeroline=False, tickfont=dict(color="#8FA0BA"))
    return fig


def show(fig, key, empty="Not enough data for this chart yet."):
    if fig is None:
        st.caption(empty)
    else:
        st.plotly_chart(fig, key=key, config={"displayModeBar": False}, **STRETCH)


def chart_box(fig, key, empty):
    with st.container(border=True):
        show(fig, key, empty)


# ----------------------------- DATA HELPERS -----------------------------
def read_csv(path):
    if not Path(path).exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read {Path(path).name}: {exc}")
        return pd.DataFrame()


def read_register(path):
    df = read_csv(path)
    return df.fillna("") if not df.empty else df


def save_csv(df, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def first_existing_column(df, candidates):
    if df is None or df.empty:
        return None
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def numeric_total(df, candidates):
    col = first_existing_column(df, candidates)
    return None if col is None else pd.to_numeric(df[col], errors="coerce").sum(min_count=1)


def numeric_average(df, candidates):
    col = first_existing_column(df, candidates)
    return None if col is None else pd.to_numeric(df[col], errors="coerce").mean()


def count_status(df, accepted):
    col = first_existing_column(df, ["Status", "Review Status"])
    if col is None or df.empty:
        return None
    return int(df[col].astype(str).str.strip().str.lower().isin(accepted).sum())


def fmt_value(value, suffix=""):
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, float):
        return f"{value:.1f}{suffix}"
    return f"{int(value):,}{suffix}"


def ppe_evidence(history):
    return {
        "Inspections recorded": len(history) if not history.empty else None,
        "People detected": numeric_total(history, ["People Detected"]),
        "Missing hard hats detected": numeric_total(history, ["Missing Hard Hats"]),
        "Missing vests detected": numeric_total(history, ["Missing Vests"]),
        "PPE violations recorded": numeric_total(history, ["PPE Violations"]),
        "PPE item compliance average (%)": numeric_average(history, ["PPE Item Compliance (%)"]),
    }


def ppe_item_compliance(history):
    """Worn items / (worn + missing items), from Milestone 2 counts."""
    vals = [numeric_total(history, [c]) for c in ("Hard Hats", "Safety Vests", "Missing Hard Hats", "Missing Vests")]
    if all(v is not None and not pd.isna(v) for v in vals):
        den = sum(vals)
        if den:
            return float((vals[0] + vals[1]) / den * 100)
    avg = numeric_average(history, ["PPE Item Compliance (%)"])
    return None if avg is None or pd.isna(avg) else float(avg)


def history_frame(history):
    if history.empty:
        return pd.DataFrame()
    h = history.copy()
    tcol = first_existing_column(h, ["Date and Time"])
    h["Time"] = pd.to_datetime(h[tcol], errors="coerce") if tcol else pd.NaT
    for name in ["PPE Item Compliance (%)", "Missing Hard Hats", "Missing Vests", "PPE Violations", "People Detected"]:
        col = first_existing_column(h, [name])
        if col:
            h[name] = pd.to_numeric(h[col], errors="coerce")
    if h["Time"].notna().any():
        h = h.sort_values("Time")
    h = h.reset_index(drop=True)
    h["Inspection #"] = range(1, len(h) + 1)
    return h


# ----------------------------- REGISTER HELPERS -----------------------------
def build_rule_status_table(rules):
    if rules is None or rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)
    r = rules.copy().fillna("")
    for col in RULE_COLUMNS:
        if col not in r.columns:
            r[col] = ""
    extras = [c for c in r.columns if c not in RULE_COLUMNS]
    r = r[RULE_COLUMNS + extras].astype(str).replace({"nan": "", "None": "", "NaT": ""})
    r["Evidence Status"] = r["Evidence Status"].replace("", "Not provided")
    r["Reviewer Decision"] = r["Reviewer Decision"].replace("", "Not reviewed")
    return r


def seed_india_references(existing):
    """Add any missing India starter references. Existing rows and reviews are never overwritten."""
    current = build_rule_status_table(existing)
    known = set(current["Rule ID"].astype(str).str.strip())
    additions = [row for row in INDIA_REGULATORY_REFERENCES if row["Rule ID"] not in known]
    if additions or not RULES_FILE.exists():
        current = build_rule_status_table(pd.concat([current, pd.DataFrame(additions)], ignore_index=True))
        save_csv(current, RULES_FILE)
    return current


def validate_rules(df):
    errors = []
    if df.empty:
        return errors
    ids = df["Rule ID"].astype(str).str.strip()
    if (ids == "").any():
        errors.append("Every requirement needs a Rule ID.")
    dups = ids[ids.duplicated() & (ids != "")].unique().tolist()
    if dups:
        errors.append("Duplicate Rule IDs: " + ", ".join(dups))
    for _, r in df.iterrows():
        rid = str(r["Rule ID"]).strip() or "(blank ID)"
        dec = str(r["Reviewer Decision"]).strip().lower()
        ev = str(r["Evidence Status"]).strip().lower()
        if not str(r["Authority / Reference"]).strip():
            errors.append(f"{rid}: the authority / exact reference is required.")
        if dec != "not reviewed" and not str(r["Reviewer"]).strip():
            errors.append(f"{rid}: a reviewer name is required when a decision is recorded.")
        if dec == "verified compliant" and ev not in ("evidence uploaded", "verified by reviewer"):
            errors.append(f"{rid}: cannot be 'Verified compliant' while evidence status is '{r['Evidence Status']}'.")
    return errors


def stamp_review_dates(old, new):
    new = new.copy()
    old_dec = dict(zip(old["Rule ID"].astype(str), old["Reviewer Decision"].astype(str))) if not old.empty else {}
    for i, row in new.iterrows():
        dec = str(row["Reviewer Decision"])
        if dec != "Not reviewed" and old_dec.get(str(row["Rule ID"])) != dec:
            new.at[i, "Review Date"] = date.today().isoformat()
    return new


def log_rule_changes(old, new):
    rows, stamp = [], datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    watched = ["Evidence Status", "Reviewer Decision", "Reviewer", "Linked Evidence", "Reviewer Notes"]
    old_i = old.drop_duplicates("Rule ID", keep="last").set_index("Rule ID") if not old.empty else pd.DataFrame()
    new_i = new.drop_duplicates("Rule ID", keep="last").set_index("Rule ID")
    for rid, nr in new_i.iterrows():
        if old_i.empty or rid not in old_i.index:
            rows.append({"Changed At": stamp, "Rule ID": rid, "Field": "(rule)", "Old": "", "New": "added"})
            continue
        orow = old_i.loc[rid]
        for col in watched:
            if str(orow.get(col, "")) != str(nr.get(col, "")):
                rows.append({"Changed At": stamp, "Rule ID": rid, "Field": col,
                             "Old": str(orow.get(col, "")), "New": str(nr.get(col, ""))})
    if not old_i.empty:
        for rid in old_i.index:
            if rid not in new_i.index:
                rows.append({"Changed At": stamp, "Rule ID": rid, "Field": "(rule)", "Old": "present", "New": "removed"})
    if rows:
        save_csv(pd.concat([read_register(RULES_LOG_FILE), pd.DataFrame(rows)], ignore_index=True), RULES_LOG_FILE)


def import_requirements(uploaded):
    """Add many requirements from a CSV, with the same checks as the form."""
    if uploaded is None:
        return
    sig = (uploaded.name, uploaded.size)
    if st.session_state.get("sig_rules") == sig:
        return
    try:
        new = pd.read_csv(uploaded).fillna("")
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        return
    if new.empty:
        st.error("The file has no rows.")
        return
    new = build_rule_status_table(new)
    current = build_rule_status_table(read_register(RULES_FILE))
    errs = validate_rules(new)
    if not current.empty:
        dup = sorted(set(new["Rule ID"].str.strip()) & set(current["Rule ID"].str.strip()))
        if dup:
            errs.append("Rule IDs already in the register: " + ", ".join(dup))
    if errs:
        for e in errs:
            st.error(e)
        return
    updated = stamp_review_dates(current, build_rule_status_table(pd.concat([current, new], ignore_index=True)))
    log_rule_changes(current, updated)
    save_csv(updated, RULES_FILE)
    st.session_state["sig_rules"] = sig
    st.session_state["flash"] = f"{len(new)} requirements imported."
    st.rerun()


def category_readiness(rules):
    if rules.empty:
        return pd.DataFrame()
    r = rules[rules["Reviewer Decision"].str.lower() != "not applicable"].copy()
    if r.empty:
        return pd.DataFrame()
    r["ok"] = r["Reviewer Decision"].str.lower() == "verified compliant"
    g = r.groupby("Category")["ok"].agg(["sum", "count"]).reset_index()
    g["Verified compliant (%)"] = (g["sum"] / g["count"] * 100).round(1)
    g["Requirements"] = g["count"]
    return g[["Category", "Requirements", "Verified compliant (%)"]]


def load_data():
    history = read_csv(HISTORY_FILE)
    incidents, info = prepare_incidents(read_csv(INCIDENT_FILE), history)
    st.session_state["m2_info"] = info
    rules_raw = read_register(RULES_FILE)
    if not RULES_FILE.exists():          # seed the India library only on first run
        rules_raw = seed_india_references(rules_raw)
    return history, incidents, rules_raw, read_register(ASSESSMENTS_FILE)


# ----------------------------- INSURANCE EVIDENCE LOGIC -----------------------------
RISK_BANDS = (33, 66)   # Lower < 33 <= Moderate < 66 <= Elevated


def compute_risk(sev_mean_points, inspections_with_alerts_pct, ppe_noncompliance_pct, open_share_pct):
    """Transparent 0-100 risk indicator from up to four components; missing ones are dropped and
    the remaining weights are re-normalised. Severity is rescaled so Low = 0 and Critical = 100."""
    parts = []
    if sev_mean_points is not None:
        parts.append(("Alert severity", (sev_mean_points - 1) / 3 * 100, 0.40))
    if inspections_with_alerts_pct is not None:
        parts.append(("Inspections with alerts", inspections_with_alerts_pct, 0.25))
    if ppe_noncompliance_pct is not None:
        parts.append(("PPE non-compliance", ppe_noncompliance_pct, 0.25))
    if open_share_pct is not None:
        parts.append(("Unresolved alerts", open_share_pct, 0.10))
    if not parts:
        return None, "Not assessed", []
    wsum = sum(w for _, _, w in parts)
    comps = [{"name": n, "value": round(float(max(0, min(100, v))), 1), "weight": w / wsum} for n, v, w in parts]
    score = round(sum(c["value"] * c["weight"] for c in comps), 1)
    level = "Elevated" if score >= RISK_BANDS[1] else "Moderate" if score >= RISK_BANDS[0] else "Lower"
    return score, level, comps


def build_insurance_exposure(history, incidents):
    """Transparent prototype risk indicator (not an actuarial score); see compute_risk().
    Unknown severities are excluded and counted. False alarms/duplicates are removed upstream."""
    if incidents.empty:
        return {"available": False,
                "reason": "No active incident records are connected. Analyse an image in Milestone 2 and save its alerts to the incident log."}

    sev_col = first_existing_column(incidents, ["Severity", "Observed Severity"])
    status_col = first_existing_column(incidents, ["Status", "Review Status"])
    alert_col = first_existing_column(incidents, ["Alert", "Incident Type", "Incident"])
    conf_col = first_existing_column(incidents, ["Confidence (%)", "Confidence", "Detection Confidence (%)"])
    inspection_col = first_existing_column(incidents, ["Inspection", "Image", "Inspection Image"])
    total, idx = len(incidents), incidents.index

    sev = (incidents[sev_col].fillna("").astype(str).str.strip().str.lower()
           if sev_col else pd.Series([""] * total, index=idx))
    points = {"low": 1, "medium": 2, "high": 3, "critical": 4}
    known = sev.map(points).dropna()
    unknown_severity = int((~sev.isin(points)).sum())
    sev_mean = float(known.mean()) if not known.empty else None

    status = (incidents[status_col].fillna("").astype(str).str.strip().str.lower()
              if status_col else pd.Series([""] * total, index=idx))
    open_count = int(status.isin(OPEN_STATUSES).sum())
    confirmed_count = int(status.isin(CONFIRMED_STATUSES).sum())
    open_share = (open_count / total * 100) if total else None

    hist_n = len(history) if not history.empty else 0
    insp_share = None
    if inspection_col and hist_n:
        insp_share = min(100.0, incidents[inspection_col].dropna().nunique() / hist_n * 100)
    comp_pct = ppe_item_compliance(history)
    ppe_nc = None if comp_pct is None else max(0.0, 100 - comp_pct)
    score, level, components = compute_risk(sev_mean, insp_share, ppe_nc, open_share)

    conf_avg = None
    if conf_col:
        vals = pd.to_numeric(incidents[conf_col], errors="coerce").dropna()
        if not vals.empty:
            conf_avg = round(float(vals.mean()), 1)

    severity_counts = sev.replace("", "Unknown").str.title().value_counts().to_dict()
    alert_counts = (incidents[alert_col].fillna("Unspecified").astype(str).value_counts().to_dict() if alert_col else {})
    insp_counts = (incidents[inspection_col].fillna("Unspecified").astype(str).value_counts()
                   if inspection_col else pd.Series(dtype="int64"))
    inspection_summary = (insp_counts.rename_axis("Inspection").reset_index(name="Alert records")
                          if not insp_counts.empty else pd.DataFrame(columns=["Inspection", "Alert records"]))
    n_hist = len(history) if not history.empty else 0
    mh, mv = numeric_total(history, ["Missing Hard Hats"]), numeric_total(history, ["Missing Vests"])
    info = st.session_state.get("m2_info", {})

    factors = [f"{total} active incident/alert records imported from Milestone 2.",
               "Severity distribution: " + (", ".join(f"{k}: {v}" for k, v in severity_counts.items()) or "not available") + ".",
               f"{open_count} of {total} records are open/pending/unresolved."]
    if info.get("false_alarms"):
        factors.append(f"{info['false_alarms']} records marked 'False alarm' were excluded.")
    if info.get("duplicates_removed"):
        factors.append(f"{info['duplicates_removed']} duplicate rows in the incident log were ignored.")
    if confirmed_count:
        factors.append(f"{confirmed_count} records are marked confirmed/reviewed in the source log.")
    if inspection_col:
        factors.append(f"Alerts are linked to {len(insp_counts)} inspection images.")
    if conf_avg is not None:
        factors.append(f"Mean model detection confidence: {conf_avg:.1f}% (confidence is not proof of an incident).")
    if n_hist:
        factors.append(f"Inspection history holds {n_hist} records (missing hard hats {fmt_value(mh)}, missing vests {fmt_value(mv)}).")
    if unknown_severity:
        factors.append(f"{unknown_severity} records have missing/unrecognised severity.")

    recs = []
    if open_count:
        recs.append(f"Supervisor review is needed for {open_count} open/pending records before treating them as confirmed incidents.")
    if unknown_severity:
        recs.append("Complete severity information for records with unknown severity.")
    if n_hist:
        recs.append("Keep the original inspection images and annotated evidence with matching inspection references.")
    recs.append("If an actual injury, property loss or claim event occurred, attach the incident report and policy details for insurer/broker review.")
    if not confirmed_count:
        recs.append("No records are confirmed/reviewed; do not treat these PPE alerts as insurance claims.")

    return {"available": True, "total": total, "open": open_count, "confirmed": confirmed_count,
            "unknown_severity": unknown_severity, "severity_counts": severity_counts, "alert_counts": alert_counts,
            "inspection_summary": inspection_summary, "confidence_avg": conf_avg,
            "severity_component": next((c["value"] for c in components if c["name"] == "Alert severity"), None),
            "unresolved_component": round(open_share, 1) if open_share is not None else None,
            "components": components, "score": score, "level": level, "factors": factors, "recommendations": recs, "inspection_count": n_hist}


def suggest_action(alert):
    a = str(alert).lower()
    if "hard hat" in a or "helmet" in a:
        return ("Verify the alert on the original image. If confirmed, the worker must wear an approved hard hat "
                "before work continues and the supervisor briefs the crew.")
    if "vest" in a:
        return ("Verify the alert on the original image. If confirmed, enforce high-visibility clothing in the "
                "work area and record the outcome.")
    return "Verify the alert with the site supervisor and record the outcome."


def next_assessment_id(existing):
    nums = []
    if not existing.empty and "Assessment ID" in existing.columns:
        for v in existing["Assessment ID"].astype(str):
            if v.startswith("INS-") and v[4:].isdigit():
                nums.append(int(v[4:]))
    return f"INS-{(max(nums) if nums else 0) + 1:03d}"


# ----------------------------- CHARTS (real records only) -----------------------------
def chart_compliance_trend(h):
    col = "PPE Item Compliance (%)"
    if h.empty or col not in h.columns:
        return None
    d = h.dropna(subset=[col])
    if d.empty:
        return None
    img_col = first_existing_column(d, ["Image"])
    names = d[img_col].astype(str) if img_col else [""] * len(d)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["Inspection #"], y=d[col], mode="lines+markers+text", name="Per inspection",
                             line=dict(color=C["steel"], width=3), marker=dict(size=9, color="#0B1426", line=dict(color="#FFFFFF", width=2)),
                             fill="tozeroy", fillcolor="rgba(59,130,246,.15)", text=[f"{v:.0f}" for v in d[col]],
                             textposition="top center", textfont=dict(color="#E6EDF7", size=11), customdata=names,
                             hovertemplate="Inspection %{x}<br>%{y:.1f}%<br>%{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["Inspection #"], y=d[col].rolling(3, min_periods=1).mean(), mode="lines",
                             name="3-inspection average", line=dict(color=C["orange"], width=2, dash="dot")))
    fig.update_layout(title="PPE item compliance across inspections",
                      yaxis=dict(range=[0, 118], tickvals=[0, 25, 50, 75, 100]), xaxis=dict(dtick=1))
    return style(fig, 330)



def chart_missing_ppe(h):
    cols = [c for c in ("Missing Hard Hats", "Missing Vests") if c in h.columns] if not h.empty else []
    if not cols:
        return None
    fig = go.Figure()
    colors = {"Missing Hard Hats": C["red"], "Missing Vests": C["steel"]}
    for c in cols:
        vals = h[c].fillna(0)
        fig.add_trace(go.Bar(x=h["Inspection #"], y=vals, name=c, marker_color=colors[c],
                             text=[str(int(v)) if v else "" for v in vals], textposition="inside", textfont=dict(color="#FFFFFF")))
    fig.update_layout(barmode="stack", title="Missing PPE detections per inspection", xaxis=dict(dtick=1), bargap=0.3)
    return style(fig, 330)



def chart_gauge_compliance(value):
    if value is None:
        return None
    fig = go.Figure(go.Indicator(mode="gauge+number", value=round(value, 1), number={"suffix": "%", "font": {"size": 36, "color": "#F1F5F9"}},
                                 gauge={"axis": {"range": [0, 100], "tickcolor": "#64748B"}, "bar": {"color": C["steel"], "thickness": 0.3},
                                        "bgcolor": "#16233B", "borderwidth": 0}))
    fig.update_layout(title="Overall PPE item compliance")
    return style(fig, 300, legend=False)



def chart_gauge_exposure(score, level):
    if score is None:
        return None
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix": " / 100", "font": {"size": 34, "color": "#F1F5F9"}},
                                 gauge={"axis": {"range": [0, 100], "tickcolor": "#64748B"}, "bar": {"color": "#E6EDF7", "thickness": 0.28},
                                        "bgcolor": "#16233B", "borderwidth": 0,
                                        "steps": [{"range": [0, 33], "color": "rgba(34,197,94,.30)"},
                                                  {"range": [33, 66], "color": "rgba(245,179,1,.30)"},
                                                  {"range": [66, 100], "color": "rgba(239,68,68,.30)"}]}))
    fig.update_layout(title=f"{level} risk indicator")
    return style(fig, 290, legend=False)



def chart_score_build(a):
    comps = a.get("components") or []
    if not comps:
        return None
    palette = [C["steel"], C["orange"], C["red"], C["yellow"]]
    fig = go.Figure()
    for i, c in enumerate(comps):
        pts = c["value"] * c["weight"]
        fig.add_trace(go.Bar(y=["Score"], x=[pts], orientation="h", marker_color=palette[i % 4],
                             name=f"{c['name']} ({c['value']:.0f}/100 x {c['weight']*100:.0f}%)",
                             text=[f"{pts:.1f}"], textposition="inside"))
    fig.update_layout(barmode="stack", title="How the score is built (points contributed)",
                      xaxis=dict(range=[0, 100], title="Points out of 100"), yaxis=dict(showticklabels=False))
    return style(fig, 290)


def chart_donut(counts, title, colors=None):
    counts = {k: v for k, v in (counts or {}).items() if v}
    if not counts:
        return None
    df = pd.DataFrame({"label": list(counts.keys()), "n": list(counts.values())})
    fig = px.pie(df, names="label", values="n", hole=0.64, color="label", color_discrete_map=colors or {}, title=title)
    fig.update_traces(textinfo="value", sort=False, marker=dict(line=dict(color="#111C31", width=2)), textfont=dict(color="#FFFFFF"))
    fig.add_annotation(text=str(int(df["n"].sum())), x=0.5, y=0.5, showarrow=False, font=dict(size=28, color="#F1F5F9"))
    return style(fig, 300)



def chart_status(incidents):
    col = first_existing_column(incidents, ["Status", "Review Status"])
    if incidents.empty or col is None:
        return None
    df = incidents[col].fillna("Unspecified").astype(str).str.title().value_counts().rename_axis("Status").reset_index(name="Records")
    fig = px.bar(df, x="Status", y="Records", text="Records", color="Status",
                 color_discrete_map={"Open": C["yellow"], "Confirmed": C["green"], "Pending": C["orange"],
                                     "Reviewed": C["green"], "Draft": C["slate"], "Unresolved": C["red"]},
                 title="Incident status")
    fig.update_traces(textposition="outside")
    return style(fig, 290, legend=False)


def chart_alerts_timeline(incidents):
    col = first_existing_column(incidents, ["Logged At"])
    if incidents.empty or col is None:
        return None
    t = pd.to_datetime(incidents[col], errors="coerce").dropna()
    if t.empty:
        return None
    d = t.dt.date.value_counts().sort_index().rename_axis("Date").reset_index(name="Alerts")
    fig = px.bar(d, x="Date", y="Alerts", text="Alerts", title="Alerts logged per day")
    fig.update_traces(marker_color=C["steel"], textposition="outside")
    return style(fig, 290, legend=False)


def chart_confidence(incidents):
    col = first_existing_column(incidents, ["Confidence (%)", "Confidence"])
    if incidents.empty or col is None:
        return None
    v = pd.to_numeric(incidents[col], errors="coerce").dropna()
    if v.empty:
        return None
    fig = px.histogram(v.to_frame("Confidence (%)"), x="Confidence (%)", nbins=10, title="Model confidence of alerts")
    fig.update_traces(marker_color=C["slate"])
    fig.update_layout(yaxis_title="Alerts")
    return style(fig, 290, legend=False)


def chart_by_inspection(summary):
    if summary is None or summary.empty:
        return None
    d = summary.head(10).iloc[::-1]
    fig = px.bar(d, x="Alert records", y="Inspection", orientation="h", text="Alert records", title="Alerts by inspection image")
    fig.update_traces(marker_color=C["steel"], textposition="outside")
    return style(fig, 290, legend=False)


def chart_alert_types(counts):
    if not counts:
        return None
    d = pd.DataFrame({"Alert": list(counts.keys()), "Records": list(counts.values())}).iloc[::-1]
    fig = px.bar(d, x="Records", y="Alert", orientation="h", text="Records", title="Alert types")
    fig.update_traces(marker_color=C["orange"], textposition="outside")
    return style(fig, 290, legend=False)


def chart_findings(findings):
    if findings.empty:
        return None
    d = findings.groupby(["Area", "Priority"]).size().reset_index(name="Findings")
    fig = px.bar(d, y="Area", x="Findings", color="Priority", orientation="h", color_discrete_map=PRIORITY_COLORS,
                 category_orders={"Priority": ["High", "Medium", "Info"]}, title="Findings by area")
    return style(fig, 300)


def chart_category(cat):
    if cat.empty:
        return None
    c = cat.iloc[::-1]
    fig = px.bar(c, x="Verified compliant (%)", y="Category", orientation="h",
                 text=[f"{p:.0f}% of {n}" for p, n in zip(c["Verified compliant (%)"], c["Requirements"])],
                 title="Verified compliant, by category")
    fig.update_traces(marker_color=C["green"], textposition="outside")
    fig.update_layout(xaxis=dict(range=[0, 125]))
    return style(fig, 340, legend=False)


def chart_evidence(rules):
    if rules.empty:
        return None
    d = rules["Evidence Status"].value_counts().reindex(EVIDENCE_STATUSES, fill_value=0).rename_axis("Evidence status").reset_index(name="Requirements")
    fig = px.bar(d, x="Evidence status", y="Requirements", text="Requirements", title="Evidence status of requirements")
    fig.update_traces(marker_color=C["steel"], textposition="outside")
    return style(fig, 340, legend=False)


# ----------------------------- REPORT BUILDERS -----------------------------
INSURANCE_LIMITATION = ("The risk indicator is a transparent prototype calculation from incident evidence. It is not an insurer's "
                        "rating and does not determine premium, coverage, claim probability or claim eligibility. AI PPE alerts are "
                        "observations requiring human verification; they are not proof of injury, loss or a claim.")


def make_auto_insurance_report(a):
    lines = ["# BuildSure AI - Insurance Evidence Summary",
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "", "## Incident evidence summary"]
    if not a.get("available"):
        lines.append("No incident data is connected; a summary could not be prepared.")
    else:
        if a.get("score") is not None:
            lines += [f"- Risk indicator: {a['level']} ({a['score']} / 100; weighted mix of severity, inspections with alerts, PPE non-compliance and unresolved alerts)"]
        lines += [f"- Incident records included: {a.get('total', 0)}",
                  f"- Open / pending records: {a.get('open', 0)}",
                  f"- Confirmed / reviewed records: {a.get('confirmed', 0)}",
                  f"- Records with unknown severity: {a.get('unknown_severity', 0)}",
                  "", "## Observed alert categories"]
        lines += [f"- {k}: {v}" for k, v in a.get("alert_counts", {}).items()] or ["- Not available"]
        lines += ["", "## Inspection references"]
        summary = a.get("inspection_summary")
        if summary is not None and not summary.empty:
            lines += [f"- {r['Inspection']}: {r['Alert records']} alert record(s)" for _, r in summary.iterrows()]
        else:
            lines.append("- No inspection reference summary is available.")
        lines += ["", "## Key risk drivers"] + [f"- {f}" for f in a.get("factors", [])]
        lines += ["", "## Recommended actions"] + [f"- {r}" for r in a.get("recommendations", [])]
        lines += ["", "## Follow-up information to collect",
                  "- Human verification and investigation notes",
                  "- Original inspection image/evidence file and retention location",
                  "- Corrective action and closure evidence",
                  "- Insurance policy wording, schedule and relevant coverage details",
                  "- Medical, repair or loss documents, if applicable"]
    lines += ["", "## Important limitation", INSURANCE_LIMITATION]
    return "\n".join(lines)


def make_compliance_report(history, incidents, rules, findings):
    ev = ppe_evidence(history)
    lines = ["# BuildSure AI - Milestone 3 Compliance Report",
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "", "## Data reviewed",
             f"- Milestone 2 inspection records: {fmt_value(ev['Inspections recorded'])}",
             f"- Active incident records: {len(incidents) if not incidents.empty else 0}",
             f"- Open / pending incidents: {fmt_value(count_status(incidents, OPEN_STATUSES))}", "",
             "## Available PPE evidence"]
    for k, v in ev.items():
        if k != "Inspections recorded":
            lines.append(f"- {k}: {fmt_value(v, '%' if 'average' in k else '')}")
    lines += ["", "## Automated agent findings"]
    if findings.empty:
        lines.append("- No findings.")
    else:
        lines += [f"- [{f['Priority']}] {f['Area']}: {f['Finding']} Action: {f['Recommended action']}" for _, f in findings.iterrows()]
    lines += ["", "## Regulatory validation workflow"]
    if rules.empty:
        lines.append("No regulatory requirements have been entered. No compliance conclusion can be made.")
    else:
        for _, r in rules.iterrows():
            lines.append(f"- {r['Rule ID']} - {r['Requirement']}: {r['Reviewer Decision']} (Evidence: {r['Evidence Status']}; "
                         f"reviewer: {r['Reviewer'] or 'n/a'}; date: {r['Review Date'] or 'n/a'}).")
    lines += ["", "## Interpretation and limitations",
              "- PPE detections are model observations requiring human verification, not proof of a legal breach.",
              "- Regulatory applicability depends on location, authority, work activity and approved source.",
              "- This report is not a legal compliance certificate."]
    return "\n".join(lines)


def make_insurance_report(assessments):
    lines = ["# BuildSure AI - Insurance Assessment Register",
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    if assessments.empty:
        lines.append("No reviewed incidents have been added to the register.")
    else:
        for _, r in assessments.iterrows():
            lines += [f"## Assessment {r.get('Assessment ID', '')}", f"- Date: {r.get('Assessment Date', '')}",
                      f"- Incident reference: {r.get('Incident Reference', '')}", f"- Incident type: {r.get('Incident Type', '')}",
                      f"- Observed severity: {r.get('Observed Severity', '')}", f"- Evidence reference: {r.get('Evidence Reference', '')}",
                      f"- Policy reference: {r.get('Policy Reference', '')}", f"- Review status: {r.get('Review Status', '')}",
                      f"- Reviewer: {r.get('Reviewer', '')}", f"- Description: {r.get('Description', '')}",
                      f"- Corrective action: {r.get('Corrective Action', '')}", ""]
    return "\n".join(lines)


def handle_upload(uploaded, target, kind, sig_key, label):
    if uploaded is None:
        return
    sig = (uploaded.name, uploaded.size)
    if st.session_state.get(sig_key) == sig:
        return
    try:
        check = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not process {label} CSV: {exc}")
        return
    if check.empty:
        st.error(f"The uploaded {label} is empty.")
        return
    chk = column_check(check, kind)
    missing = chk[chk["Status"] == "Missing"]["Needed by Milestone 3"].tolist()
    save_csv(check, target)
    st.session_state[sig_key] = sig
    st.session_state["flash"] = f"{label.capitalize()} saved and loaded." + (
        f" Columns not found (will show 'N/A'): {', '.join(missing)}." if missing else "")
    st.rerun()


def connection_panel(history, incidents):
    """Compact, neutral status for the two Milestone 2 files (file names only, no full paths)."""
    items = [("Inspection history", HISTORY_FILE, history, "history", "records"),
             ("Incident log", INCIDENT_FILE, incidents, "incidents", "active alerts")]
    for col, (label, path, df, kind, unit) in zip(st.columns(2), items):
        with col, st.container(border=True):
            p = Path(path) if path else None
            ok = df is not None and not df.empty
            when = ""
            if p is not None and p.exists():
                when = " · updated " + datetime.fromtimestamp(p.stat().st_mtime).strftime("%d %b %Y, %H:%M")
            st.markdown(f"**{'🟢' if ok else '🔴'} {label}**")
            if ok:
                st.caption(f"{len(df)} {unit} · {p.name if p else ''}{when}")
            else:
                st.caption("Not found. Upload the CSV below.")
            with st.expander("Column mapping"):
                try:
                    raw = read_csv(p) if p is not None else pd.DataFrame()
                    if raw.empty:
                        st.caption("No file to check.")
                    else:
                        st.dataframe(column_check(raw, kind), hide_index=True, **STRETCH)
                except Exception as exc:
                    st.caption(f"Could not check columns: {exc}")


PPE_HIGH_BELOW, PPE_MEDIUM_BELOW = 60, 80      # PPE item compliance (%) thresholds
VIOLATION_HIGH_SHARE = 0.5                        # share of inspections with PPE violations


def build_findings(hist, ev, a, rules, ppe_pct):
    """Rule-based Compliance Agent. Every finding is an observation from Milestone 2 data
    or the regulatory register, with the threshold that triggered it stated in the text."""
    rows = []

    def add(area, priority, finding, action):
        rows.append({"Area": area, "Priority": priority, "Finding": finding, "Recommended action": action})

    n_insp = ev.get("Inspections recorded")
    # PPE compliance
    if ppe_pct is None:
        add("Data quality", "Info", "PPE compliance could not be calculated from the connected inspection history.",
            "Check that the inspection history CSV has the hard hat, vest and missing-item columns.")
    elif ppe_pct < PPE_HIGH_BELOW:
        add("PPE compliance", "High", f"PPE item compliance is {ppe_pct:.1f}%, below the {PPE_HIGH_BELOW}% high-priority threshold.",
            "Hold a site safety briefing, enforce PPE checks at site entry and re-inspect the affected areas.")
    elif ppe_pct < PPE_MEDIUM_BELOW:
        add("PPE compliance", "Medium", f"PPE item compliance is {ppe_pct:.1f}%, below the {PPE_MEDIUM_BELOW}% follow-up threshold.",
            "Reinforce PPE requirements with supervisors and track the trend over the next inspections.")
    else:
        add("PPE compliance", "Info", f"PPE item compliance is {ppe_pct:.1f}%.", "Maintain current PPE controls and continue inspections.")

    # Missing items
    def affected(col):
        if hist is not None and not hist.empty and col in hist.columns:
            return int((pd.to_numeric(hist[col], errors="coerce").fillna(0) > 0).sum())
        return None

    mh, mv = ev.get("Missing hard hats detected"), ev.get("Missing vests detected")
    if mh is not None and not pd.isna(mh) and mh > 0:
        n = affected("Missing Hard Hats")
        where = f" across {n} of {int(n_insp)} inspections" if n is not None and n_insp else ""
        add("Hard hats", "High", f"{int(mh)} missing hard hat detections{where}.",
            "Verify the original images; where confirmed, stop work for the affected worker until an approved hard hat is worn.")
    if mv is not None and not pd.isna(mv) and mv > 0:
        n = affected("Missing Vests")
        where = f" across {n} of {int(n_insp)} inspections" if n is not None and n_insp else ""
        add("Safety vests", "Medium", f"{int(mv)} missing high-visibility vest detections{where}.",
            "Verify the original images; where confirmed, enforce high-visibility clothing in the work area.")

    # Violations across inspections
    nv = affected("PPE Violations")
    if nv is not None and n_insp:
        if nv / n_insp >= VIOLATION_HIGH_SHARE:
            add("Inspections", "High", f"{nv} of {int(n_insp)} inspections recorded PPE violations (threshold {int(VIOLATION_HIGH_SHARE*100)}%).",
                "Review what the repeated violations have in common (area, shift, crew) and address the cause.")
        elif nv > 0:
            add("Inspections", "Medium", f"{nv} of {int(n_insp)} inspections recorded PPE violations.",
                "Review the affected inspections with the site supervisor.")

    # Incident alerts
    if a.get("available"):
        sc = a.get("severity_counts", {})
        hi = sc.get("High", 0) + sc.get("Critical", 0)
        if hi:
            add("Incident alerts", "High", f"{hi} alert(s) are rated High or Critical severity.",
                "Prioritise supervisor verification of these alerts and record the outcome.")
        if a.get("open", 0):
            add("Incident alerts", "Medium", f"{a['open']} of {a['total']} alerts are still open or pending review.",
                "Have a supervisor verify each open alert and update its status in the incident log.")
        if a.get("unknown_severity", 0):
            add("Data quality", "Medium", f"{a['unknown_severity']} alerts have missing or unrecognised severity.",
                "Complete the severity field so these alerts can be assessed.")
        if a.get("confidence_avg") is not None and a["confidence_avg"] < 60:
            add("Data quality", "Info", f"Mean model confidence is {a['confidence_avg']:.1f}%, so detections need closer manual checking.",
                "Verify detections against the original images before acting on them.")
    else:
        add("Data quality", "Info", "No incident log is connected.", "Connect the Milestone 2 incident log to assess alerts.")

    # Regulatory register
    if rules is None or rules.empty:
        add("Regulatory register", "Medium", "No regulatory requirements are registered.",
            "Restore the India reference library or import verified requirements.")
    else:
        dec = rules["Reviewer Decision"].value_counts()
        if dec.get("Verified non-compliant", 0):
            add("Regulatory register", "High", f"{int(dec['Verified non-compliant'])} requirement(s) were verified non-compliant by a reviewer.",
                "Assign corrective actions and record closure evidence.")
        nr = int(dec.get("Not reviewed", 0))
        if nr == len(rules):
            add("Regulatory register", "Medium", f"None of the {len(rules)} requirements has a reviewer decision yet.",
                "Work through the Regulatory Workflow page: link evidence and record reviewer decisions.")
        elif nr:
            add("Regulatory register", "Info", f"{nr} of {len(rules)} requirements still await a reviewer decision.",
                "Complete the remaining reviews in the Regulatory Workflow page.")

    df = pd.DataFrame(rows, columns=["Area", "Priority", "Finding", "Recommended action"])
    df["_o"] = df["Priority"].map({"High": 0, "Medium": 1, "Info": 2})
    df = df.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)
    actions = list(dict.fromkeys(r["Recommended action"] for r in rows if r["Priority"] in ("High", "Medium")))
    return df, actions


def go_to_page(target):
    st.session_state["workspace_nav"] = target


# ----------------------------- LOAD DATA -----------------------------
history, incidents, rules_raw, assessments = load_data()
rules = build_rule_status_table(rules_raw)
evidence_now = ppe_evidence(history)
assessment_now = build_insurance_exposure(history, incidents)
hist_df = history_frame(history)
item_compliance = ppe_item_compliance(history)
findings_df, actions_list = build_findings(hist_df, evidence_now, assessment_now, rules, item_compliance)

# ----------------------------- SIDEBAR + HERO -----------------------------
PAGES = ["Overview", "Compliance Agent", "Regulatory Workflow", "Insurance Agent", "Reports"]
ICONS = {"Overview": "🏗️", "Compliance Agent": "✅", "Regulatory Workflow": "📋", "Insurance Agent": "🛡️", "Reports": "📄"}

with st.sidebar:
    st.markdown('<div class="brand"><i></i>BuildSure AI</div>', unsafe_allow_html=True)
    st.caption("Construction risk intelligence, Milestone 3")
    st.divider()
    page = st.radio("Workspace", PAGES, format_func=lambda p: f"{ICONS[p]}  {p}", label_visibility="collapsed", key="workspace_nav")

n_conn = int(not history.empty) + int(not incidents.empty)
status_txt = {2: "Milestone 2 data connected", 1: "Milestone 2 data partly connected", 0: "Milestone 2 data not found"}[n_conn]
status_cls = {2: "ok", 1: "warn", 0: "bad"}[n_conn]
with st.sidebar:
    st.divider()
    st.markdown(f'<div class="side-status side-{status_cls}">● {status_txt}</div>', unsafe_allow_html=True)
    st.caption("AI detections are observations for human review, not legal findings. The insurance risk assessment is a "
               "transparent indicator, not an insurer rating or claim decision.")

if st.session_state.pop("theme_new", False):
    st.warning("Dark theme file created. Stop the app and run it again once so tables and inputs also turn dark.")

flash = st.session_state.pop("flash", None)
if flash:
    st.success(flash)

# ============================= OVERVIEW =============================
if page == "Overview":
    page_header("Dashboard", "Site-wide visibility of PPE compliance, alerts and regulatory reviews")
    open_inc = count_status(incidents, OPEN_STATUSES)
    confirmed_inc = count_status(incidents, CONFIRMED_STATUSES)
    done_set = ["Verified compliant", "Verified non-compliant", "Not applicable"]
    reviewed = int(rules["Reviewer Decision"].isin(done_set).sum()) if not rules.empty else 0
    compliant = int((rules["Reviewer Decision"] == "Verified compliant").sum()) if not rules.empty else 0
    pending_assessments = 0
    if not assessments.empty and "Review Status" in assessments.columns:
        pending_assessments = int(assessments["Review Status"].astype(str).str.lower().isin(["pending human review", "draft"]).sum())
    ev = evidence_now

    k = st.columns(4)
    with k[0]:
        kpi("Inspections analysed", fmt_value(ev["Inspections recorded"]), f"{fmt_value(ev['People detected'])} people detected")
    with k[1]:
        kpi("PPE compliance", "N/A" if item_compliance is None else f"{item_compliance:.1f}%", "Worn items ÷ (worn + missing)", tone="blue", badge="%")
    with k[2]:
        kpi("Open incident alerts", fmt_value(open_inc), f"{fmt_value(confirmed_inc)} confirmed / reviewed", tone="alert" if open_inc else "", badge="URGENT" if open_inc else "")
    with k[3]:
        kpi("Regulatory reviews", f"{reviewed}/{len(rules)}" if not rules.empty else "0/0", f"{compliant} verified compliant")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        chart_box(chart_compliance_trend(hist_df), "ov_trend",
                  "No inspection history with PPE compliance values yet. Upload the Milestone 2 history CSV below.")
    with right:
        chart_box(chart_missing_ppe(hist_df), "ov_missing", "No missing-PPE counts in the inspection history.")

    c1, c2, c3 = st.columns(3)
    with c1:
        sev_counts = assessment_now.get("severity_counts") if assessment_now.get("available") else None
        chart_box(chart_donut(sev_counts, "Alerts by severity", SEV_COLORS), "ov_sev", "No incident records connected.")
    with c2:
        dec_counts = rules["Reviewer Decision"].value_counts().to_dict() if not rules.empty else {}
        chart_box(chart_donut(dec_counts, "Reviewer decisions", DECISION_COLORS), "ov_dec", "No regulatory requirements registered.")
    with c3:
        with st.container(border=True):
            panel("Regulatory review progress")
            total_rules = len(rules)
            pct = round((reviewed / total_rules) * 100) if total_rules else 0
            st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:end"><span style="color:#8FA0BA;font-size:.84rem">Requirements reviewed</span><strong style="font-size:1.7rem;color:#fff">{pct}%</strong></div><div class="progress-track"><div class="progress-fill" style="width:{pct}%"></div></div><div style="font-size:.78rem;color:#8FA0BA">{reviewed} reviewed · {max(total_rules-reviewed,0)} awaiting review</div>', unsafe_allow_html=True)
            st.write("")
            for label, value, icon in [("Regulatory requirements", f"{max(total_rules-reviewed,0)} awaiting review", "📋"),
                                       ("Incident alerts", f"{fmt_value(open_inc)} open / pending", "🚧"),
                                       ("Insurance assessments", f"{pending_assessments} pending / draft", "🛡️")]:
                st.markdown(f'<div class="activity-row"><span>{icon} &nbsp; {label}</span><strong style="float:right;color:#E6EDF7">{value}</strong></div>', unsafe_allow_html=True)

    with st.container(border=True):
        panel("Priority focus areas")
        if findings_df.empty:
            st.caption("No findings yet. Connect Milestone 2 data to see focus areas.")
        else:
            items = "".join(
                f'<div class="theme"><div class="theme-icon">{AREA_ICON.get(r["Area"], "📌")}</div><div>'
                f'<div class="theme-title">{escape(str(r["Area"]))}<span class="prio prio-{str(r["Priority"]).lower()}">{escape(str(r["Priority"]))}</span></div>'
                f'<div class="theme-desc">{escape(str(r["Finding"]))}</div></div></div>' for _, r in findings_df.head(4).iterrows())
            st.markdown(f'<div class="theme-grid">{items}</div>', unsafe_allow_html=True)

    head("Quick actions")
    quick = [("📋", "Review requirements", "Check references and reviewer decisions", "Open regulatory workflow", "qa_reg", "Regulatory Workflow"),
             ("🛡️", "Review incident evidence", "Inspect connected alerts and records", "Open insurance agent", "qa_ins", "Insurance Agent"),
             ("✅", "View agent findings", "See observations and actions", "Open compliance agent", "qa_comp", "Compliance Agent"),
             ("📄", "Generate reports", "Prepare evidence-based summaries", "Open reports", "qa_reports", "Reports")]
    for col, (icon, title, desc, label, key, target) in zip(st.columns(4), quick):
        with col:
            st.markdown(f'<div class="quick-card"><div class="quick-icon">{icon}</div><div class="quick-title">{title}</div>'
                        f'<div class="quick-desc">{desc}</div></div>', unsafe_allow_html=True)
            st.button(label, key=key, on_click=go_to_page, args=(target,), **STRETCH)

    st.write("")
    with st.container(border=True):
        panel("Recent site activity")
        if incidents.empty:
            st.info("No Milestone 2 incident records are connected yet.")
        else:
            display_cols = [c for c in ["Logged At", "Inspection", "Worker", "Alert", "Severity", "Status"] if c in incidents.columns]
            if not display_cols:
                display_cols = list(incidents.columns[:6])
            st.dataframe(incidents[display_cols].tail(6), hide_index=True, **STRETCH)

    head("Data connection")
    connection_panel(history, incidents)
    with st.expander("Upload / replace Milestone 2 data"):
        u1 = st.file_uploader("Inspection history CSV", type=["csv"], key="m2_history")
        handle_upload(u1, UPLOAD_HISTORY, "history", "sig_history", "inspection history")
        u2 = st.file_uploader("Incident log CSV", type=["csv"], key="m2_incidents")
        handle_upload(u2, UPLOAD_INCIDENTS, "incidents", "sig_incidents", "incident log")

# ============================= COMPLIANCE AGENT =============================
elif page == "Compliance Agent":
    page_header("Compliance Agent", "Potential safety observations from Milestone 2 evidence, with recommended actions.")
    n_high = int((findings_df["Priority"] == "High").sum()) if not findings_df.empty else 0
    n_med = int((findings_df["Priority"] == "Medium").sum()) if not findings_df.empty else 0
    to_review = int((rules["Reviewer Decision"] == "Not reviewed").sum()) if not rules.empty else 0

    k = st.columns(4)
    with k[0]:
        kpi("High-priority findings", n_high, "Require prompt review", tone="alert", badge="URGENT" if n_high else "")
    with k[1]:
        kpi("Medium-priority findings", n_med, "Require follow-up", C["yellow"])
    with k[2]:
        kpi("Requirements to review", to_review, "From the regulatory register", C["steel"])
    with k[3]:
        kpi("PPE compliance", "N/A" if item_compliance is None else f"{item_compliance:.1f}%", "From Milestone 2 counts", tone="blue", badge="%")

    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        chart_box(chart_findings(findings_df), "ca_find", "No agent findings to chart.")
    with c2:
        chart_box(chart_gauge_compliance(item_compliance), "ca_gauge", "No PPE counts available.")
    with c3:
        chart_box(chart_missing_ppe(hist_df), "ca_missing", "No missing-PPE counts in the inspection history.")

    st.caption(f"High: PPE compliance below {PPE_HIGH_BELOW}%, any missing hard hat, High/Critical alerts, "
               f"{int(VIOLATION_HIGH_SHARE*100)}%+ of inspections with violations, or a verified non-compliant requirement. "
               "Every finding is an observation for human verification.")
    st.markdown("**Agent findings**")
    if findings_df.empty:
        st.info("No agent findings can be generated from the currently connected evidence and register.")
    else:
        pr = st.multiselect("Filter by priority", ["High", "Medium", "Info"], default=["High", "Medium", "Info"],
                            key="compliance_priority_filter")
        view = findings_df[findings_df["Priority"].isin(pr)].copy()
        view["Priority"] = view["Priority"].map(PRIORITY_ICON).fillna(view["Priority"])
        st.dataframe(view, hide_index=True, height=340, **STRETCH)

    st.markdown("**Actions for the site team**")
    if actions_list:
        for act in actions_list:
            st.markdown(f"- {act}")
    else:
        st.success("No additional actions were generated from the current data.")

# ============================= REGULATORY WORKFLOW =============================
elif page == "Regulatory Workflow":
    page_header("Regulatory Workflow", "India central OSH Code references, evidence tracking and reviewer decisions.")
    cur = build_rule_status_table(read_register(RULES_FILE))
    dcount = cur["Reviewer Decision"].value_counts() if not cur.empty else pd.Series(dtype=int)
    k = st.columns(4)
    with k[0]:
        kpi("Requirements", len(cur), "In the register", C["steel"])
    with k[1]:
        kpi("Verified compliant", int(dcount.get("Verified compliant", 0)), "Confirmed by a reviewer", C["green"])
    with k[2]:
        kpi("Verified non-compliant", int(dcount.get("Verified non-compliant", 0)), "Needs corrective action", C["red"])
    with k[3]:
        kpi("Awaiting review", int(dcount.get("Not reviewed", 0)), "No decision yet", C["yellow"])

    st.write("")
    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        chart_box(chart_category(category_readiness(cur)), "rw_cat", "No reviewed requirements to chart.")
    with c2:
        chart_box(chart_evidence(cur), "rw_ev", "No requirements registered.")
    with c3:
        chart_box(chart_donut(dcount.to_dict(), "Reviewer decisions", DECISION_COLORS), "rw_dec", "No requirements registered.")

    with st.container(border=True):
        st.markdown("**Reference library**")
        st.caption(f"{len(INDIA_REGULATORY_REFERENCES)} central OSH Code topics are preloaded as Not reviewed / Not provided. "
                   "The Code came into force on 21 November 2025; Central Rules and State requirements must also be checked.")
        for title, url in INDIA_LEGAL_SOURCES:
            st.markdown(f"- [{title}]({url})")
        if st.button("Restore missing reference topics", key="restore_india_refs"):
            before = len(cur)
            cur = seed_india_references(cur)
            st.session_state["flash"] = f"{len(cur) - before} missing reference(s) added; existing reviews were preserved."
            st.rerun()

    with st.expander("Import additional requirements from a CSV file"):
        st.caption("Columns: " + ", ".join(RULE_COLUMNS[:8]) + " and optionally Reviewer Decision, Reviewer, Review Date, Reviewer Notes.")
        import_requirements(st.file_uploader("Requirements CSV", type=["csv"], key="rules_csv"))

    with st.expander("Add one requirement"):
        with st.form("add_regulatory_requirement", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                rule_id = st.text_input("Rule ID", placeholder="REG-001")
                category = st.selectbox("Category", ["Employer safety duties", "Design and engineering safety", "Accident reporting",
                                                     "Dangerous occurrence reporting", "Occupational safety standards",
                                                     "Safety committee and safety officers", "Health, safety and working conditions",
                                                     "Worker welfare and first aid", "Building codes", "Environmental regulations",
                                                     "Inspection requirements", "Insurance requirements", "Other"])
                requirement = st.text_input("Requirement description")
                authority = st.text_input("Authority / exact reference (required)")
                jurisdiction = st.text_input("Jurisdiction / site location")
            with c2:
                evidence_required = st.text_area("Evidence required for validation", height=80)
                linked_evidence = st.text_input("Linked evidence (inspection image / incident references)")
                evidence_status = st.selectbox("Evidence status", EVIDENCE_STATUSES)
                reviewer_decision = st.selectbox("Reviewer decision", DECISIONS)
                reviewer = st.text_input("Reviewer name (required if a decision is chosen)")
            reviewer_notes = st.text_area("Reviewer notes", height=70)
            add_rule = st.form_submit_button("Add requirement", type="primary")
        if add_rule:
            new_row = {"Rule ID": rule_id.strip(), "Category": category, "Requirement": requirement.strip(),
                       "Authority / Reference": authority.strip(), "Jurisdiction": jurisdiction.strip(),
                       "Evidence Required": evidence_required.strip(), "Linked Evidence": linked_evidence.strip(),
                       "Evidence Status": evidence_status, "Reviewer Decision": reviewer_decision, "Reviewer": reviewer.strip(),
                       "Review Date": date.today().isoformat() if reviewer_decision != "Not reviewed" else "",
                       "Reviewer Notes": reviewer_notes.strip()}
            errs = validate_rules(build_rule_status_table(pd.DataFrame([new_row])))
            if not requirement.strip():
                errs.append("The requirement description is required.")
            if not cur.empty and cur["Rule ID"].str.strip().eq(rule_id.strip()).any():
                errs.append("That Rule ID already exists. Use a unique ID.")
            if errs:
                for e in errs:
                    st.error(e)
            else:
                updated = build_rule_status_table(pd.concat([cur, pd.DataFrame([new_row])], ignore_index=True))
                log_rule_changes(cur, updated)
                save_csv(updated, RULES_FILE)
                st.session_state["flash"] = "Requirement saved to the regulatory register."
                st.rerun()

    with st.container(border=True):
        st.markdown("**Register**")
        if cur.empty:
            st.info("No requirements are registered. Restore the reference library or import a CSV.")
        else:
            edited = st.data_editor(cur, num_rows="dynamic", key="regulatory_editor",
                                    column_config={"Evidence Status": st.column_config.SelectboxColumn(options=EVIDENCE_STATUSES),
                                                   "Reviewer Decision": st.column_config.SelectboxColumn(options=DECISIONS),
                                                   "Review Date": st.column_config.TextColumn(disabled=True)}, **STRETCH)
            b1, b2 = st.columns([1, 4])
            with b1:
                save_clicked = st.button("Save changes", type="primary")
            with b2:
                st.download_button("Download register (CSV)", cur.to_csv(index=False).encode("utf-8"),
                                   "milestone3_regulatory_register.csv", "text/csv")
            if save_clicked:
                new = build_rule_status_table(edited.fillna(""))
                errs = validate_rules(new)
                if new.empty:
                    errs.append("The register cannot be saved empty. Keep at least one row.")
                if errs:
                    for e in errs:
                        st.error(e)
                else:
                    new = stamp_review_dates(cur, new)
                    log_rule_changes(cur, new)
                    save_csv(new, RULES_FILE)
                    st.session_state.pop("regulatory_editor", None)
                    st.session_state["flash"] = "Regulatory register saved."
                    st.rerun()
            with st.expander("Change log"):
                log = read_register(RULES_LOG_FILE)
                if log.empty:
                    st.info("No changes recorded yet.")
                else:
                    st.dataframe(log.tail(200), hide_index=True, **STRETCH)

# ============================= INSURANCE AGENT =============================
elif page == "Insurance Agent":
    page_header("Insurance Agent", "Risk assessment and evidence organisation from Milestone 2 incident records, for human insurance review.")
    a = assessment_now
    open_count = a.get("open", 0) if a.get("available") else count_status(incidents, OPEN_STATUSES)
    assessment_count = len(assessments) if not assessments.empty else 0
    pending_count = 0
    if not assessments.empty and "Review Status" in assessments.columns:
        pending_count = int(assessments["Review Status"].astype(str).str.lower().isin(["pending human review", "draft"]).sum())

    k = st.columns(3)
    with k[0]:
        kpi("Incident records", len(incidents), "From Milestone 2 incident log", C["steel"])
    with k[1]:
        kpi("Open / pending", fmt_value(open_count), "Awaiting supervisor review", C["yellow"])
    with k[2]:
        kpi("Assessment files", assessment_count, f"{pending_count} pending / draft", C["green"])

    st.write("")
    st.markdown("**Insurance risk assessment**")
    if not a.get("available") or a.get("score") is None:
        st.info(a.get("reason", "Severity information is missing, so a risk assessment cannot be generated."))
    else:
        g1, g2 = st.columns([1, 1.3])
        with g1:
            chart_box(chart_gauge_exposure(a["score"], a["level"]), "ins_gauge", "No score available.")
        with g2:
            chart_box(chart_score_build(a), "ins_build", "No score components available.")
        st.caption("Score = weighted mix of: alert severity (Low = 0 to Critical = 100), share of inspections that raised alerts, "
                   "PPE non-compliance from inspection counts, and share of alerts still unresolved. Weights shown in the chart legend "
                   "are re-balanced if a component has no data. Bands: Lower below 33, Moderate 33 to 66, Elevated 66 and above.")
        d1, d2 = st.columns(2)
        with d1:
            with st.container(border=True):
                panel("Key risk drivers")
                for f in a["factors"]:
                    st.markdown(f"- {f}")
        with d2:
            with st.container(border=True):
                panel("Recommended actions")
                for r_ in a["recommendations"]:
                    st.markdown(f"- {r_}")

    st.write("")
    if a.get("available"):
        r1 = st.columns(3)
        with r1[0]:
            chart_box(chart_donut(a["severity_counts"], "Alerts by severity", SEV_COLORS), "ins_sev", "No severity data.")
        with r1[1]:
            chart_box(chart_status(incidents), "ins_status", "No status data.")
        with r1[2]:
            chart_box(chart_alert_types(a["alert_counts"]), "ins_types", "No alert types.")
        r2 = st.columns(3)
        with r2[0]:
            chart_box(chart_by_inspection(a["inspection_summary"]), "ins_insp", "No inspection references.")
        with r2[1]:
            chart_box(chart_alerts_timeline(incidents), "ins_time", "No timestamps in the incident log.")
        with r2[2]:
            chart_box(chart_confidence(incidents), "ins_conf", "No confidence values in the incident log.")

    st.markdown("**Incident evidence register**")
    if incidents.empty:
        st.info("No incident records are connected. Upload milestone2_incident_log.csv from the Overview page.")
    else:
        wanted = ["Logged At", "Inspection", "Worker", "Alert", "Severity", "Confidence (%)", "Status"]
        cols = [c for c in wanted if c in incidents.columns] or list(incidents.columns[:7])
        st.dataframe(incidents[cols], hide_index=True, height=260, **STRETCH)

    with st.expander("Evidence completeness checklist"):
        st.caption("Information to collect for a review. Missing fields do not mean a claim is invalid.")
        st.dataframe(pd.DataFrame([
            ("Incident details and date", "Incident log / supervisor record"),
            ("Inspection image or original evidence file", "M2 stores a filename/reference; confirm the file itself is retained"),
            ("Human verification and investigation notes", "Supervisor / site incident investigation"),
            ("Corrective action and closure evidence", "Site safety team"),
            ("Insurance policy and coverage details", "Policy document / insurer"),
            ("Medical, repair or loss documents, if applicable", "Relevant authorised records")],
            columns=["Information to collect", "Suggested source"]), hide_index=True, **STRETCH)

    with st.expander("Create an insurance assessment record from an incident"):
        if incidents.empty:
            st.info("No active incidents to review yet.")
        else:
            inc = incidents.reset_index(drop=True)
            insp_col = first_existing_column(inc, ["Inspection", "Image", "Inspection Image"])
            alert_col = first_existing_column(inc, ["Alert", "Incident Type", "Incident"])
            sev_col = first_existing_column(inc, ["Severity", "Observed Severity"])
            status_col = first_existing_column(inc, ["Status", "Review Status"])
            time_col = first_existing_column(inc, ["Logged At"])
            wl_col = first_existing_column(inc, ["Worker (per image)", "Worker", "Person"])
            conf_col = first_existing_column(inc, ["Confidence (%)", "Confidence"])

            def val(row, col):
                return "" if col is None else str(row.get(col, ""))

            # Unique references: identical rows get an occurrence suffix so they cannot collide.
            refs, seen = [], {}
            for _, rw in inc.iterrows():
                base = f"{val(rw, insp_col)} | {val(rw, time_col)} | {val(rw, wl_col)} | {val(rw, alert_col)} | {val(rw, conf_col)}"
                seen[base] = seen.get(base, 0) + 1
                refs.append(base if seen[base] == 1 else f"{base} (#{seen[base]})")

            existing = read_register(ASSESSMENTS_FILE)
            done = set(existing["Incident Reference"].astype(str)) if (not existing.empty and "Incident Reference" in existing.columns) else set()
            pick = st.selectbox("Select an incident", list(range(len(inc))),
                                format_func=lambda i: f"#{i + 1}  {val(inc.iloc[i], insp_col)}  {val(inc.iloc[i], alert_col)}  "
                                                      f"{val(inc.iloc[i], sev_col)}  {val(inc.iloc[i], status_col)}")
            row, ref = inc.iloc[pick], refs[pick]
            st.dataframe(pd.DataFrame({"Field": ["Inspection image/reference", "Logged at", "Worker label", "Alert", "Severity", "Status", "Confidence (%)"],
                                       "Value": [val(row, insp_col), val(row, time_col), val(row, wl_col), val(row, alert_col),
                                                 val(row, sev_col), val(row, status_col), val(row, conf_col)]}),
                         hide_index=True, **STRETCH)
            if ref in done:
                st.info("This incident is already in the assessment register.")
            else:
                with st.form("review_incident_form"):
                    reviewer_name = st.text_input("Reviewer / responsible person (required)")
                    review_status = st.selectbox("Review status", ["Pending human review", "Reviewed", "Draft"])
                    policy_reference = st.text_input("Insurance policy reference (optional)")
                    corrective = st.text_area("Corrective action (suggested; edit as needed)", value=suggest_action(val(row, alert_col)), key=f"ca_{pick}")
                    extra = st.text_area("Additional verified facts or information still required (optional)")
                    submit_review = st.form_submit_button("Save assessment record", type="primary")
                if submit_review:
                    if not reviewer_name.strip():
                        st.error("Enter the reviewer / responsible person.")
                    else:
                        description = (f"Model alert: {val(row, alert_col)} (confidence {val(row, conf_col)}%) on {val(row, insp_col)}. "
                                       f"Source status: {val(row, status_col)}. AI observation until verified by the reviewer.")
                        record = {"Assessment ID": next_assessment_id(existing),
                                  "Assessment Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                  "Incident Date": val(row, time_col), "Incident Reference": ref,
                                  "Incident Type": val(row, alert_col), "Observed Severity": val(row, sev_col) or "Unknown",
                                  "Evidence Reference": val(row, insp_col), "Policy Reference": policy_reference.strip(),
                                  "Evidence Available": "Yes" if val(row, insp_col) else "Not confirmed",
                                  "Review Status": review_status, "Reviewer": reviewer_name.strip(),
                                  "Description": description + (f" Reviewer notes: {extra.strip()}" if extra.strip() else ""),
                                  "Corrective Action": corrective.strip(), "Missing Information": extra.strip()}
                        save_csv(pd.concat([existing, pd.DataFrame([record])], ignore_index=True), ASSESSMENTS_FILE)
                        st.session_state["flash"] = f"{record['Assessment ID']} added to the assessment register."
                        st.rerun()

    st.markdown("**Saved assessment records**")
    reg = read_register(ASSESSMENTS_FILE)
    if reg.empty:
        st.info("No assessment records have been saved yet.")
    else:
        show_cols = [c for c in ["Assessment ID", "Assessment Date", "Incident Type", "Observed Severity", "Evidence Reference",
                                 "Policy Reference", "Review Status", "Reviewer", "Corrective Action", "Missing Information"]
                     if c in reg.columns]
        st.dataframe(reg[show_cols], hide_index=True, height=280, **STRETCH)
        st.download_button("Download assessment register (CSV)", reg.to_csv(index=False).encode("utf-8"),
                           "milestone3_insurance_assessments.csv", "text/csv")

# ============================= REPORTS =============================
elif page == "Reports":
    page_header("Reports", "Generate a written report with AI, or download the underlying records.")
    t1, t2 = st.tabs(["AI report", "Downloads"])
    with t1:
        render_ai_report_page(history, incidents, rules, evidence_now, assessment_now)
    with t2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Compliance**")
            st.download_button("Compliance report (Markdown)", make_compliance_report(history, incidents, rules, findings_df),
                               "milestone3_compliance_report.md", "text/markdown", type="primary")
            if not findings_df.empty:
                st.download_button("Agent findings (CSV)", findings_df.to_csv(index=False).encode("utf-8"),
                                   "milestone3_agent_findings.csv", "text/csv")
            if not rules.empty:
                st.download_button("Requirement register (CSV)", rules.to_csv(index=False).encode("utf-8"),
                                   "milestone3_validation_results.csv", "text/csv")
        with c2:
            st.markdown("**Insurance**")
            st.download_button("Insurance report (Markdown)",
                               make_insurance_report(assessments) + "\n\n" + make_auto_insurance_report(assessment_now),
                               "milestone3_insurance_report.md", "text/markdown", type="primary")
            if not assessments.empty:
                st.download_button("Assessment register (CSV)", assessments.to_csv(index=False).encode("utf-8"),
                                   "milestone3_insurance_assessments.csv", "text/csv")
