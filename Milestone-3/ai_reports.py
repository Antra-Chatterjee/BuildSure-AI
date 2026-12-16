"""
BuildSure AI | Milestone 3 - AI Report Generator

Layer 1: compliance_findings() - rule-based findings + actions from real data.
Layer 2: generate_report()     - Claude writes the report from those findings only.
Fallback: template_report()    - used when no API key is set or the call fails.

Nothing here invents legal requirements. Statutory references may only come
from the regulatory register that the user/mentor entered.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL = os.getenv("BUILDSURE_MODEL", "claude-sonnet-5-5")
REPORT_DIR = Path(__file__).resolve().parent / "milestone3_generated_reports"

SYSTEM_PROMPT = """You are the report-writing component of BuildSure AI, a construction
safety, compliance and insurance decision-support tool.

STRICT RULES:
- Use ONLY the evidence JSON supplied. Never invent numbers, laws, section numbers,
  regulators, penalties, premiums or claim outcomes.
- Cite a regulation only if it appears in 'regulatory_register' with an
  'Authority / Reference'. If the register is empty, say compliance cannot be concluded.
- PPE detections are AI observations needing human verification, not proof of a breach.
- The insurance exposure indicator is a transparent prototype indicator, not an
  actuarial score, premium, coverage or claim decision. State this clearly.
- Say 'Not available' for missing data. Do not guess.
- Write in clear professional prose with Markdown headings: Executive Summary,
  Evidence Reviewed, Findings, Risks, Recommended Actions, Limitations.
- Be concise. Prioritise actions by urgency."""


# ----------------------------- helpers -----------------------------
def _num(v):
    try:
        if v is None or pd.isna(v):
            return None
        return float(v)
    except Exception:
        return None


def _rules_clean(rules):
    return rules.fillna("") if rules is not None and not rules.empty else pd.DataFrame()


# ----------------------------- layer 1: findings engine -----------------------------
def compliance_findings(evidence, assessment, rules):
    """Return (findings_df, actions_list) computed only from connected data."""
    rows = []

    def add(area, level, finding, action):
        rows.append({"Area": area, "Priority": level, "Finding": finding, "Recommended action": action})

    hats = _num(evidence.get("Missing hard hats detected"))
    vests = _num(evidence.get("Missing vests detected"))
    viol = _num(evidence.get("PPE violations recorded"))
    insp = _num(evidence.get("Inspections recorded"))

    if not insp:
        add("Evidence", "High", "No Milestone 2 inspection history is connected.",
            "Upload milestone2_safety_history.csv before relying on any report.")
    else:
        if hats:
            add("PPE observation", "Medium",
                f"{int(hats)} missing hard hat detection(s) across {int(insp)} inspection record(s).",
                "Supervisor to verify against original images and record outcome.")
        if vests:
            add("PPE observation", "Medium",
                f"{int(vests)} missing vest detection(s) across {int(insp)} inspection record(s).",
                "Supervisor to verify against original images and record outcome.")
        if viol:
            add("PPE observation", "Medium",
                f"{int(viol)} PPE violation(s) recorded in inspection history.",
                "Review whether these map to a registered requirement.")
        if not (hats or vests or viol):
            add("PPE observation", "Info", "No PPE violations recorded in the connected history.",
                "Absence of detections is not proof of compliance; keep inspecting.")

    r = _rules_clean(rules)
    if r.empty:
        add("Regulatory", "High",
            "No regulatory requirements are registered, so no compliance conclusion can be made.",
            "Add applicable requirements with exact authority references confirmed by your mentor.")
    else:
        for _, row in r.iterrows():
            rid = row.get("Rule ID", "")
            dec = str(row.get("Reviewer Decision", "")).strip().lower() or "not reviewed"
            ev = str(row.get("Evidence Status", "")).strip().lower() or "not provided"
            cat = str(row.get("Category", ""))
            if dec == "not applicable":
                continue
            if dec == "verified non-compliant":
                add("Regulatory", "High", f"{rid}: reviewer confirmed NON-COMPLIANCE.",
                    "Raise corrective action and re-inspect.")
            elif dec == "verified compliant" and ev not in ("evidence uploaded", "verified by reviewer"):
                add("Regulatory", "High",
                    f"{rid}: marked compliant but evidence status is '{ev}'.",
                    "Attach evidence or revise the decision.")
            elif dec == "not reviewed":
                add("Regulatory", "Medium", f"{rid}: awaiting reviewer decision (evidence: {ev}).",
                    "Assign a reviewer.")
            if ev == "not provided" and dec != "not applicable":
                add("Documentation", "Medium", f"{rid}: no evidence provided.",
                    "Collect the evidence listed in 'Evidence Required'.")
            if "ppe" in cat.lower() and (hats or vests):
                add("Regulatory + PPE", "Medium",
                    f"{rid}: PPE-related requirement has related detections (hats={int(hats or 0)}, vests={int(vests or 0)}).",
                    "Reviewer to decide whether detections constitute non-compliance.")

    if assessment and assessment.get("available"):
        if assessment["open"]:
            add("Incidents", "Medium",
                f"{assessment['open']} of {assessment['total']} incident records are open/pending.",
                "Close out or escalate each open record.")
        if assessment["unknown_severity"]:
            add("Insurance evidence", "Medium",
                f"{assessment['unknown_severity']} record(s) have unknown severity.",
                "Complete severity before any insurer submission.")
        if not assessment["confirmed"]:
            add("Insurance evidence", "Info",
                "No incidents are marked confirmed/reviewed.",
                "Do not treat PPE alerts as insurance claims until verified.")
    else:
        add("Evidence", "High", "No incident log is connected.",
            "Upload milestone2_incident_log.csv.")

    df = pd.DataFrame(rows)
    order = {"High": 0, "Medium": 1, "Info": 2}
    if not df.empty:
        df = df.sort_values("Priority", key=lambda s: s.map(order)).reset_index(drop=True)
    return df, list(dict.fromkeys(df["Recommended action"])) if not df.empty else []


# ----------------------------- evidence pack -----------------------------
def build_pack(evidence, assessment, rules, findings):
    keep = ["total", "open", "confirmed", "unknown_severity", "severity_counts", "alert_counts",
            "repeated_workers", "confidence_avg", "score", "level", "factors", "recommendations"]
    ins = {k: assessment.get(k) for k in keep} if assessment and assessment.get("available") else {"available": False}
    r = _rules_clean(rules)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ppe_evidence": {k: (None if _num(v) is None else _num(v)) for k, v in evidence.items()},
        "regulatory_register": r.to_dict("records") if not r.empty else [],
        "insurance_exposure": ins,
        "findings": findings.to_dict("records") if not findings.empty else [],
    }


# ----------------------------- layer 2: AI narrative -----------------------------
def get_api_key():
    try:
        if "ANTHROPIC_API_KEY" in st.secrets:
            return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        pass
    return os.getenv("ANTHROPIC_API_KEY", "") or st.session_state.get("api_key_input", "")


def generate_report(kind, pack, api_key):
    """Return (markdown, source) where source is 'AI' or 'Template'."""
    if not api_key:
        return template_report(kind, pack), "Template (no API key)"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=MODEL,
            max_tokens=2500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content":
                       f"Write the '{kind}' report.\n\nEVIDENCE JSON:\n{json.dumps(pack, indent=2, default=str)}"}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        if not text:
            raise ValueError("empty response")
        return text + _footer(), "AI"
    except Exception as exc:
        st.warning(f"AI generation failed ({exc}). Showing the template report instead.")
        return template_report(kind, pack), "Template (AI call failed)"


def _footer():
    return ("\n\n---\n*Auto-generated decision-support report. AI detections are observations needing "
            "human verification. Not a legal compliance certificate, underwriting decision or claim decision.*\n")


def template_report(kind, pack):
    lines = [f"# BuildSure AI - {kind}", f"Generated: {pack['generated_at']}", "", "## Evidence reviewed"]
    for k, v in pack["ppe_evidence"].items():
        lines.append(f"- {k}: {'Not available' if v is None else v}")
    ins = pack["insurance_exposure"]
    if ins.get("total") is not None:
        lines += ["", "## Insurance exposure (prototype indicator)",
                  f"- Records: {ins['total']}, open: {ins['open']}, confirmed: {ins['confirmed']}",
                  f"- Indicator: {ins['score']} / 100 ({ins['level']})"]
    lines += ["", "## Findings"]
    if pack["findings"]:
        for f in pack["findings"]:
            lines.append(f"- **[{f['Priority']}] {f['Area']}:** {f['Finding']} -> {f['Recommended action']}")
    else:
        lines.append("- No findings.")
    return "\n".join(lines) + _footer()


# ----------------------------- Streamlit page -----------------------------
def render_ai_report_page(history, incidents, rules, evidence, assessment):
    st.markdown('<div class="kicker">Automated reporting</div>', unsafe_allow_html=True)
    st.subheader("AI Report Generator")
    st.write("Reports are generated automatically from the connected Milestone 2 data and the regulatory register. "
             "No manual typing is required.")

    findings, actions = compliance_findings(evidence, assessment, rules)
    pack = build_pack(evidence, assessment, rules, findings)

    key = get_api_key()
    if not key:
        st.text_input("Anthropic API key (optional, enables AI-written narrative)",
                      type="password", key="api_key_input",
                      help="Or set ANTHROPIC_API_KEY in .streamlit/secrets.toml. Without it, template reports are used.")
        key = st.session_state.get("api_key_input", "")

    kind = st.selectbox("Report type", ["Compliance Report", "Insurance Exposure Report",
                                        "Combined Executive Report"])

    with st.expander("Findings the agent detected (input to the report)", expanded=True):
        if findings.empty:
            st.info("No findings.")
        else:
            st.dataframe(findings, use_container_width=True, hide_index=True)

    if st.button("Generate report", type="primary"):
        with st.spinner("Generating report..."):
            text, source = generate_report(kind, pack, key)
        st.session_state["last_report"] = (kind, text, source)
        REPORT_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        (REPORT_DIR / f"{kind.lower().replace(' ', '_')}_{stamp}.md").write_text(text, encoding="utf-8")

    if "last_report" in st.session_state:
        kind_s, text, source = st.session_state["last_report"]
        st.caption(f"Source: {source}")
        with st.container(border=True):
            st.markdown(text)
        st.download_button("Download report (Markdown)", text,
                           f"milestone3_{kind_s.lower().replace(' ', '_')}.md", "text/markdown")
