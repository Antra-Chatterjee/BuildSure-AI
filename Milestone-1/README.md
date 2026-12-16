# Milestone 1 - Site Risk Monitoring & Hazard Detection

## 1. Overview
This milestone focuses on identifying potential safety hazards at construction sites using AI-based image analysis. The system analyzes uploaded construction site images to detect workers and identify PPE-related violations, such as missing helmets, gloves, safety vests and other protective equipment.

The main objective is to improve construction site safety by identifying potential risks and providing useful safety information.

## 2. Key Features
- Upload construction site images for safety analysis.
- Detect workers and personal protective equipment (PPE).
- Identify missing safety equipment, such as helmets and safety vests.
- Display object detection results with visual annotations.
- Generate risk-related information based on detected safety violations.
- Maintain a history of previous safety analyses using CSV storage.

## 3. System Workflow

1. **Image Upload:** The user uploads a construction site image through the Streamlit dashboard.
2. **Image Processing:** The uploaded image is passed to the YOLO-based object detection model.
3. **Hazard Detection:** The model identifies workers, PPE items and possible PPE violations.
4. **Risk Analysis:** The system uses the detection results to highlight potential safety concerns.
5. **Result Display:** Detected objects and analysis results are displayed on the dashboard.
6. **History Storage:** Safety analysis records are saved in a CSV file for future reference.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web dashboard |
| YOLO (Ultralytics) | Object detection |
| Hugging Face Hub | Accessing the pretrained detection model |
| OpenCV / Image Processing | Image handling, where used |
| Pandas | CSV data handling |

## 5. Model and Dataset
The milestone uses a pretrained PPE detection model accessed through Hugging Face Hub.

The detection categories include workers, helmets, gloves, safety vests, boots, goggles and certain missing-PPE categories.

## 6. Data Storage
Safety analysis records are maintained in:

- `safety_analysis_history.csv`

This file stores historical analysis information for tracking and reviewing previous safety checks.

## 7. Expected Outcome
The system provides an AI-assisted approach to construction site safety monitoring by identifying visible PPE-related hazards, displaying detection results and maintaining safety analysis records.

## 8. How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run dashboard.py
```

---

**Project:** BuildSure AI – Agentic AI for Safety Monitoring with Construction Risk Analytics

**Milestone:** 1 – Site Risk Monitoring & Hazard Detection
