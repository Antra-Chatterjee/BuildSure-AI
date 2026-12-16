"""
BuildSure AI | Milestone 2 -> Milestone 3 connector.

Finds the Milestone 2 CSV files wherever they live, and reports which columns
Milestone 3 can use. Milestone 3 only READS these files; it never edits them.

Search order:
1. Folder in env var BUILDSURE_M2_DIR (or Streamlit secret M2_DATA_DIR)
2. Milestone 3 app folder
3. Parent folder
4. Sibling folders whose name contains 'milestone2' / 'milestone_2' / 'm2'
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

FILES = {
    "history": "milestone2_safety_history.csv",
    "incidents": "milestone2_incident_log.csv",
}

# Columns Milestone 3 looks for. Alternatives are accepted (case-insensitive).
EXPECTED = {
    "history": {
        "People Detected": ["People Detected"],
        "Missing Hard Hats": ["Missing Hard Hats"],
        "Missing Vests": ["Missing Vests"],
        "PPE Violations": ["PPE Violations"],
        "PPE Item Compliance (%)": ["PPE Item Compliance (%)"],
    },
    "incidents": {
        "Severity": ["Severity", "Observed Severity"],
        "Status": ["Status", "Review Status"],
        "Alert / type": ["Alert", "Incident Type", "Incident"],
        "Confidence": ["Confidence (%)", "Confidence", "Detection Confidence (%)"],
        "Worker": ["Worker", "Worker ID", "Person"],
        "Inspection / image": ["Inspection", "Image", "Inspection Image"],
    },
}


def _search_dirs():
    dirs = []
    env = os.getenv("BUILDSURE_M2_DIR", "")
    try:
        env = env or st.secrets.get("M2_DATA_DIR", "")
    except Exception:
        pass
    if env:
        dirs.append(Path(env).expanduser())
    dirs += [BASE_DIR, BASE_DIR.parent]
    try:
        for p in BASE_DIR.parent.iterdir():
            n = p.name.lower().replace(" ", "").replace("-", "").replace("_", "")
            if p.is_dir() and p != BASE_DIR and ("milestone2" in n or n in ("m2",)):
                dirs.append(p)
    except Exception:
        pass
    return dirs


def locate(key):
    """Return the path of the newest matching file, or the default path in BASE_DIR."""
    found = [d / FILES[key] for d in _search_dirs() if (d / FILES[key]).exists()]
    if found:
        return max(found, key=lambda p: p.stat().st_mtime)
    return BASE_DIR / FILES[key]


def column_check(df, key):
    """Return a table of expected columns and whether each was found."""
    rows = []
    cols = {str(c).strip().lower(): c for c in df.columns} if not df.empty else {}
    for label, options in EXPECTED[key].items():
        hit = next((cols[o.lower()] for o in options if o.lower() in cols), None)
        rows.append({"Needed by Milestone 3": label,
                     "Found in CSV as": hit or "Missing",
                     "Status": "Connected" if hit else "Missing"})
    return pd.DataFrame(rows)


def render_connection_status(history, incidents):
    """Show where each file was loaded from and whether the columns line up."""
    for key, df, title in [("history", history, "Inspection history"),
                           ("incidents", incidents, "Incident log")]:
        path = locate(key)
        with st.container(border=True):
            st.markdown(f"**{title}**")
            if path.exists() and not df.empty:
                import datetime as _dt
                modified = _dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                st.success(f"Connected: {len(df)} rows from `{path}` (last updated {modified})")
                chk = column_check(df, key)
                st.dataframe(chk, use_container_width=True, hide_index=True)
                missing = chk[chk["Status"] == "Missing"]["Needed by Milestone 3"].tolist()
                if missing:
                    st.warning("Missing columns will show 'Not available' in reports: " + ", ".join(missing))
            else:
                st.error(f"Not found. Expected `{FILES[key]}`. Looked in: "
                         + ", ".join(f"`{d}`" for d in _search_dirs()))

    info = st.session_state.get("m2_info")
    if info and info.get("raw"):
        st.caption(
            f"Incident log cleaning: {info['raw']} rows read, {info['duplicates_removed']} duplicates removed, "
            f"{info['false_alarms']} false alarms excluded. "
            f"{info['linked']} alerts link to an inspection row; {info['unlinked']} do not.")


def prepare_incidents(incidents, history=None):
    """Clean the Milestone 2 incident log before Milestone 3 analyses it.

    1. Removes duplicate rows (the M2 'Save to incident log' button can be
       clicked repeatedly). The latest saved row wins, so edited statuses stick.
    2. Excludes rows the reviewer marked 'False alarm' (they are not incidents).
    3. M2 labels workers 'Worker 1, Worker 2...' per image, so the same label in
       two images is a different person. The original label is kept as
       'Worker (per image)' and a unique 'Worker ID' = label + inspection + time
       is created so Milestone 3 never treats them as one person.
    4. Checks that each alert links to an inspection row in the history file
       (M2 writes the same timestamp in both files).
    """
    info = {"raw": 0, "duplicates_removed": 0, "false_alarms": 0, "linked": 0, "unlinked": 0}
    if incidents is None or incidents.empty:
        return incidents, info
    df = incidents.copy()
    info["raw"] = len(df)

    keys = [c for c in ["Logged At", "Inspection", "Worker", "Alert"] if c in df.columns]
    if keys:
        before = len(df)
        df = df.drop_duplicates(subset=keys, keep="last")
        info["duplicates_removed"] = before - len(df)

    status_col = next((c for c in df.columns if str(c).strip().lower() in ("status", "review status")), None)
    if status_col:
        fa = df[status_col].astype(str).str.strip().str.lower().isin(
            ["false alarm", "false positive", "dismissed"])
        info["false_alarms"] = int(fa.sum())
        df = df[~fa]

    if "Worker" in df.columns:
        label = df["Worker"].fillna("Unassigned").astype(str)
        insp = df["Inspection"].fillna("").astype(str) if "Inspection" in df.columns else ""
        when = df["Logged At"].fillna("").astype(str) if "Logged At" in df.columns else ""
        df["Worker ID"] = label + " | " + insp + " | " + when
        df = df.rename(columns={"Worker": "Worker (per image)"})

    if (history is not None and not history.empty and "Logged At" in df.columns
            and "Date and Time" in history.columns):
        known = set(history["Date and Time"].astype(str))
        m = df["Logged At"].astype(str).isin(known)
        info["linked"], info["unlinked"] = int(m.sum()), int((~m).sum())

    return df.reset_index(drop=True), info
