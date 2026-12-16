
import streamlit as st
from PIL import Image
import pandas as pd
import numpy as np
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from datetime import datetime
import os
import hashlib
import html
import math

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Construction Safety Monitoring",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_REPO = "iaac-maai/day4-example-ppe-detector"
MODEL_FILE = "model.pt"
HISTORY_FILE = "safety_analysis_history.csv"


# ==================================================
# 2. CUSTOM DARK DASHBOARD STYLING
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #10141e;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.dashboard-title {
    font-size: 34px;
    font-weight: 800;
    color: #f1f5f9;
    margin-bottom: 5px;
}

.dashboard-subtitle {
    color: #a6b1c2;
    font-size: 16px;
    margin-bottom: 22px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #f1f5f9;
    margin-top: 18px;
    margin-bottom: 15px;
}

.feature-card {
    background: #1b2535;
    border: 1px solid #2d3b50;
    border-left: 4px solid #f97316;
    padding: 17px;
    border-radius: 10px;
    margin-bottom: 10px;
}

.feature-item {
    color: #dbe5f2;
    padding: 5px 0;
    font-size: 14px;
}

.feature-item span {
    color: #60a5fa;
    margin-right: 7px;
}

.kpi-card {
    padding: 19px;
    border-radius: 12px;
    min-height: 112px;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 12px;
}

.kpi-orange {
    background: linear-gradient(135deg, #3c291d, #51351f);
}

.kpi-red {
    background: linear-gradient(135deg, #422329, #542831);
}

.kpi-blue {
    background: linear-gradient(135deg, #1e304c, #243e61);
}

.kpi-slate {
    background: linear-gradient(135deg, #263344, #303e50);
}

.kpi-label {
    font-size: 13px;
    color: #cbd5e1;
    margin-bottom: 9px;
}

.kpi-value {
    font-size: 30px;
    font-weight: 800;
    color: #ffffff;
}

.risk-panel {
    padding: 17px;
    border-radius: 11px;
    margin-top: 12px;
    margin-bottom: 12px;
}

.high-risk {
    background: #492329;
    border: 1px solid #a43d49;
}

.medium-risk {
    background: #49391f;
    border: 1px solid #b88732;
}

.low-risk {
    background: #193b32;
    border: 1px solid #27815f;
}

.risk-bar-track {
    width: 100%;
    height: 9px;
    background: #303a49;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 7px;
    margin-bottom: 13px;
}

.risk-bar-fill {
    height: 9px;
    border-radius: 20px;
}

.recommendation-card {
    background: #1c2939;
    border: 1px solid #35465d;
    border-radius: 9px;
    padding: 13px;
    margin-bottom: 9px;
    color: #e2e8f0;
}

.small-note {
    font-size: 12px;
    color: #9ca9ba;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD YOLO MODEL
# ==================================================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE
    )

    return YOLO(model_path)


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def normalize_name(name):

    return (
        str(name)
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
        .strip()
    )


def classify_violation(class_name):

    name = normalize_name(class_name)

    if name in ["nohardhat", "nohelmet"]:
        return "Missing Helmet"

    if name in ["nosafetyvest", "novest"]:
        return "Missing Safety Vest"

    return None


def get_risk_level(score):

    if score >= 80:
        return "LOW"

    elif score >= 50:
        return "MEDIUM"

    return "HIGH"


def get_risk_matrix(violations):

    rows = [
        "5 - Almost Certain",
        "4 - Likely",
        "3 - Possible",
        "2 - Unlikely",
        "1 - Rare"
    ]

    columns = [
        "1 - Negligible",
        "2 - Minor",
        "3 - Moderate",
        "4 - Major",
        "5 - Catastrophic"
    ]

    matrix = pd.DataFrame(
        0,
        index=rows,
        columns=columns
    )

    for item in violations:

        confidence = item["Confidence"]
        impact = item["Impact"]

        probability = min(
            5,
            max(1, math.ceil(confidence * 5))
        )

        row = 5 - probability
        col = impact - 1

        matrix.iloc[row, col] += 1

    return matrix


def calculate_risk_score(helmet_count, vest_count):

    # Illustrative penalty-based score.
    # Missing helmets carry a higher penalty.

    penalty = (
        helmet_count * 6 +
        vest_count * 4
    )

    return max(0, 100 - penalty)


def save_history(row, run_key):

    if "saved_runs" not in st.session_state:
        st.session_state.saved_runs = set()

    if run_key in st.session_state.saved_runs:
        return

    new_data = pd.DataFrame([row])

    if os.path.exists(HISTORY_FILE):

        old_data = pd.read_csv(HISTORY_FILE)

        new_data = pd.concat(
            [old_data, new_data],
            ignore_index=True
        )

    new_data.to_csv(
        HISTORY_FILE,
        index=False
    )

    st.session_state.saved_runs.add(run_key)


# ==================================================
# 5. HEADER
# ==================================================

st.markdown(
    '<div class="dashboard-title">🦺 Construction Site Safety Monitoring</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'AI-powered construction safety monitoring with PPE detection '
    'and construction risk analytics.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Upload a construction-site image to detect workers "
    "and identify possible PPE violations."
)


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.header("⚙️ Settings")

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    st.caption(
        "Lower confidence can show more detections, "
        "including false positives."
    )

    st.divider()

    st.subheader("🤖 Model Information")

    st.write("Model: YOLO")
    st.write("Source: Hugging Face")
    st.write("Task: PPE Detection")

    st.divider()

    st.caption(
        "Educational construction safety prototype."
    )


# ==================================================
# 7. SITE RISK FEATURES
# ==================================================

st.markdown(
    '<div class="section-title">🟠 Site Risk Features</div>',
    unsafe_allow_html=True
)

features_left = [
    "Construction Site Risk Map",
    "High-Risk Zone Identification",
    "Environmental Risk Tracking",
    "Risk Heatmap"
]

features_right = [
    "Hazard Detection Panel",
    "Equipment Risk Monitoring",
    "Site Activity Monitoring",
    "AI Risk Recommendations"
]

feature_col1, feature_col2 = st.columns(2)

with feature_col1:

    st.markdown(
        '<div class="feature-card">',
        unsafe_allow_html=True
    )

    for item in features_left:

        st.markdown(
            f'<div class="feature-item">'
            f'<span>●</span>{html.escape(item)}'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)


with feature_col2:

    st.markdown(
        '<div class="feature-card">',
        unsafe_allow_html=True
    )

    for item in features_right:

        st.markdown(
            f'<div class="feature-item">'
            f'<span>●</span>{html.escape(item)}'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

st.caption(
    "Current detection focuses on people and PPE violations. "
    "Additional hazard models are required for electrical "
    "and environmental risk detection."
)

st.divider()


# ==================================================
# 8. IMAGE UPLOAD
# ==================================================

uploaded_file = st.file_uploader(
    "📸 Upload Construction Site Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    try:

        # ------------------------------------------
        # 9. MODEL PREDICTION
        # ------------------------------------------

        with st.spinner(
            "Loading YOLO model and analysing image..."
        ):

            model = load_model()

            result = model.predict(
                image,
                conf=confidence,
                verbose=False
            )[0]

        annotated_image = result.plot()[:, :, ::-1]

        # ------------------------------------------
        # 10. DISPLAY IMAGES
        # ------------------------------------------

        st.markdown(
            '<div class="section-title">🔍 Image Detection</div>',
            unsafe_allow_html=True
        )

        image_col1, image_col2 = st.columns(2)

        with image_col1:

            st.subheader("📷 Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with image_col2:

            st.subheader("🔎 Detection Result")

            st.image(
                annotated_image,
                use_container_width=True
            )

        # ------------------------------------------
        # 11. EXTRACT DETECTIONS
        # ------------------------------------------

        detections = []
        violations = []

        person_count = 0

        names = model.names

        for box in result.boxes:

            class_id = int(box.cls[0].item())

            score = float(box.conf[0].item())

            class_name = names[class_id]

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            center_x = (
                (x1 + x2) / 2
            ) / image.width

            center_y = (
                (y1 + y2) / 2
            ) / image.height

            detections.append({

                "Detected Class": class_name,

                "Confidence (%)": round(
                    score * 100, 1
                )

            })

            normalized = normalize_name(class_name)

            if normalized == "person":

                person_count += 1

            violation_type = classify_violation(
                class_name
            )

            if violation_type:

                # Estimated impact values for the demo matrix.

                if violation_type == "Missing Helmet":
                    impact = 4

                else:
                    impact = 3

                violations.append({

                    "Type": violation_type,

                    "Confidence": score,

                    "Impact": impact,

                    "X": center_x,

                    "Y": center_y

                })

        detections_df = pd.DataFrame(detections)

        # ------------------------------------------
        # 12. COUNT PPE VIOLATIONS
        # ------------------------------------------

        helmet_count = sum(
            1 for v in violations
            if v["Type"] == "Missing Helmet"
        )

        vest_count = sum(
            1 for v in violations
            if v["Type"] == "Missing Safety Vest"
        )

        total_risks = len(violations)

        # ------------------------------------------
        # 13. IMAGE ZONE ANALYSIS
        # ------------------------------------------

        zone_matrix = np.zeros(
            (3, 3),
            dtype=int
        )

        for violation in violations:

            row = min(
                2,
                int(violation["Y"] * 3)
            )

            col = min(
                2,
                int(violation["X"] * 3)
            )

            zone_matrix[row, col] += 1

        high_risk_zones = int(
            np.sum(zone_matrix >= 2)
        )

        # ------------------------------------------
        # 14. RISK SCORE
        # ------------------------------------------

        risk_score = calculate_risk_score(
            helmet_count,
            vest_count
        )

        risk_level = get_risk_level(
            risk_score
        )

        # ------------------------------------------
        # 15. KEY PERFORMANCE INDICATORS
        # ------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📊 Key Performance Indicators'
            '</div>',
            unsafe_allow_html=True
        )

        k1, k2 = st.columns(2)
        k3, k4 = st.columns(2)

        with k1:

            st.markdown(
                f"""
                <div class="kpi-card kpi-orange">
                    <div class="kpi-label">⚠️ Active Risks</div>
                    <div class="kpi-value">{total_risks}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with k2:

            st.markdown(
                f"""
                <div class="kpi-card kpi-red">
                    <div class="kpi-label">🚨 High-Risk Zones</div>
                    <div class="kpi-value">{high_risk_zones}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with k3:

            st.markdown(
                f"""
                <div class="kpi-card kpi-blue">
                    <div class="kpi-label">🔍 Hazards Detected</div>
                    <div class="kpi-value">{total_risks}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with k4:

            st.markdown(
                f"""
                <div class="kpi-card kpi-slate">
                    <div class="kpi-label">📊 Site Risk Score</div>
                    <div class="kpi-value">{risk_score}/100</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # ------------------------------------------
        # 16. RISK STATUS
        # ------------------------------------------

        st.subheader("🚦 Overall Site Risk")

        if risk_level == "HIGH":

            st.markdown(
                f"""
                <div class="risk-panel high-risk">
                    <h3 style="color:#ff8585;">
                        🔴 HIGH RISK
                    </h3>
                    <p style="color:#f1d4d4;">
                        {total_risks} PPE violations detected.
                        Immediate supervisor review is recommended.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        elif risk_level == "MEDIUM":

            st.markdown(
                f"""
                <div class="risk-panel medium-risk">
                    <h3 style="color:#ffd078;">
                        🟠 MEDIUM RISK
                    </h3>
                    <p style="color:#f3e4c6;">
                        {total_risks} PPE violations detected.
                        Corrective action is recommended.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class="risk-panel low-risk">
                    <h3 style="color:#75e5b3;">
                        🟢 LOW RISK
                    </h3>
                    <p style="color:#d1f5e5;">
                        No significant listed PPE violations detected.
                        Continue routine inspections.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.caption(
            "Risk score is an illustrative penalty-based calculation, "
            "not an official construction safety rating."
        )

        # ------------------------------------------
        # 17. RISK DISTRIBUTION
        # ------------------------------------------

        
# ------------------------------------------
# 17. RISK DISTRIBUTION
# ------------------------------------------


        # ------------------------------------------
        # 17. RISK DISTRIBUTION
        # ------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📈 Risk Distribution by Type'
            '</div>',
            unsafe_allow_html=True
        )

        risk_data = [
            {
                "name": "Missing Helmets",
                "count": helmet_count,
                "color": "🔴"
            },
            {
                "name": "Missing Safety Vests",
                "count": vest_count,
                "color": "🟠"
            }
        ]

        for item in risk_data:

            percentage = (
                item["count"] / total_risks
                if total_risks > 0
                else 0
            )

            col1, col2 = st.columns([5, 1])

            with col1:
                st.markdown(
                    f"**{item['color']} {item['name']}**"
                )

            with col2:
                st.markdown(
                    f"**{percentage * 100:.1f}%**"
                )

            st.progress(percentage)

            st.caption(
                f"{item['count']} violations detected"
            )

        if total_risks == 0:
            st.success(
                "No PPE violations detected above the selected threshold."
            )



        # ------------------------------------------
        # 18. CONSTRUCTION SITE RISK HEAT MAP
        # ------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '🌡️ Construction Site Risk Heat Map'
            '</div>',
            unsafe_allow_html=True
        )

        st.write(
            "The uploaded image is divided into nine zones "
            "to identify areas containing detected PPE violations."
        )

        zone_df = pd.DataFrame(
            zone_matrix,
            index=[
                "Top",
                "Middle",
                "Bottom"
            ],
            columns=[
                "Left",
                "Center",
                "Right"
            ]
        )

        st.dataframe(
            zone_df.style.background_gradient(
                cmap="YlOrRd"
            ).format("{:.0f}"),
            use_container_width=True
        )

        st.caption(
            "Darker cells represent more detected violations. "
            "This is an image-based heat map, not a physical "
            "construction-site floor plan."
        )

        # ------------------------------------------
        # 19. PROBABILITY × IMPACT MATRIX
        # ------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '⚠️ Probability × Impact Risk Matrix'
            '</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Detected violations are grouped by model confidence "
            "and estimated impact for demonstration purposes."
        )

        risk_matrix = get_risk_matrix(
            violations
        )

        st.dataframe(
            risk_matrix.style.background_gradient(
                cmap="YlOrRd"
            ).format("{:.0f}"),
            use_container_width=True
        )

        st.markdown(
            """
            **Risk matrix legend**

            🟢 Low &nbsp;&nbsp;
            🟡 Medium &nbsp;&nbsp;
            🟠 High &nbsp;&nbsp;
            🔴 Critical
            """
        )

        st.caption(
            "Model confidence is not the same as the probability "
            "of an accident. Impact levels are illustrative assumptions."
        )

        # ------------------------------------------
        # 20. SAFETY RECOMMENDATIONS
        # ------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '🤖 AI Risk Recommendations'
            '</div>',
            unsafe_allow_html=True
        )

        recommendations = []

        if helmet_count > 0:

            recommendations.append(
                "🔴 Ensure workers wear approved protective helmets "
                "before entering or working at the site."
            )

        if vest_count > 0:

            recommendations.append(
                "🟠 Ensure workers wear high-visibility safety vests "
                "to improve visibility."
            )

        if high_risk_zones > 0:

            recommendations.append(
                "⚠️ Prioritise supervisor inspection of image areas "
                "containing multiple PPE violations."
            )

        if person_count == 0:

            recommendations.append(
                "⚠️ No people were detected. Check image quality "
                "and manually verify the site."
            )

        if not recommendations:

            recommendations.append(
                "🟢 No listed PPE violations detected. "
                "Continue regular safety inspections."
            )

        for recommendation in recommendations:

            st.markdown(
                f"""
                <div class="recommendation-card">
                    {html.escape(recommendation)}
                </div>
                """,
                unsafe_allow_html=True
            )

        # ------------------------------------------
        # 21. DETECTION DETAILS
        # ------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📋 All Detected Objects'
            '</div>',
            unsafe_allow_html=True
        )

        if not detections_df.empty:

            st.dataframe(
                detections_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No objects were detected above the confidence threshold."
            )

        # ------------------------------------------
        # 22. SAVE ANALYSIS HISTORY
        # ------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📁 Analysis History'
            '</div>',
            unsafe_allow_html=True
        )

        image_hash = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()

        run_key = f"{image_hash}_{confidence:.2f}"

        history_row = {

            "Date and Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Image": uploaded_file.name,

            "People Detected": person_count,

            "Missing Helmets": helmet_count,

            "Missing Vests": vest_count,

            "Total Risks": total_risks,

            "Risk Score": risk_score,

            "Risk Level": risk_level

        }

        save_history(
            history_row,
            run_key
        )

        if os.path.exists(HISTORY_FILE):

            history = pd.read_csv(
                HISTORY_FILE
            )

            st.dataframe(
                history.tail(20),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ Download Analysis History",
                data=history.to_csv(index=False).encode("utf-8"),
                file_name="safety_analysis_history.csv",
                mime="text/csv"
            )

        # ------------------------------------------
        # 23. FOOTER
        # ------------------------------------------

        st.divider()

        st.caption(
            "Construction Safety Monitoring | YOLO PPE Detection | "
            "Hugging Face Model | Educational Prototype"
        )

        st.caption(
            "Model predictions can be incorrect. All safety "
            "concerns must be verified by a human site supervisor."
        )

    except Exception as error:

        st.error(
            "The model could not analyse the image. "
            "Please check your internet connection and installed packages."
        )

        st.exception(error)


# ==================================================
# 24. EMPTY STATE
# ==================================================

else:

    st.markdown(
        """
        ### 📸 How to use

        1. Upload a JPG or PNG construction-site image.
        2. Wait for the YOLO model to analyse the image.
        3. Review the annotated detection result.
        4. Check the risk indicators and distribution.
        5. Review the heat maps and safety recommendations.

        **Current model detection scope:**

        - Person
        - Hardhat
        - Missing Hardhat
        - Safety Vest
        - Missing Safety Vest

        Exposed electrical cables are not currently included
        in this model.
        """
    )
