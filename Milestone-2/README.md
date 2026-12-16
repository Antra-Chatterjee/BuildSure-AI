# Milestone 2 – Safety Intelligence & Worker Protection

## 1. Overview
This milestone focuses on improving construction worker safety through AI-based PPE compliance monitoring, safety alerts and incident tracking. The system helps identify workers who are not following required safety practices and provides information to support safety monitoring.

## 2. Key Features
- Detect workers and personal protective equipment (PPE).
- Identify missing hard hats and safety vests.
- Monitor worker safety compliance.
- Generate safety alerts based on detected violations.
- Maintain incident records for review.
- Display safety analytics through an interactive dashboard.

## 3. System Workflow

1. **Image Input:** Construction site images are provided for safety analysis.
2. **PPE Detection:** The AI model identifies workers and their protective equipment.
3. **Compliance Monitoring:** The system identifies missing safety equipment.
4. **Safety Alerts:** Potential safety violations are presented as alerts.
5. **Incident Management:** Alerts can be reviewed and recorded in the incident log.
6. **Dashboard Analytics:** Safety information and monitoring history are displayed through the dashboard.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard |
| YOLO / Object Detection | PPE detection |
| Pandas | Data handling |
| CSV | Safety history and incident storage |

## 5. Data Storage

The milestone maintains the following records:

- `milestone2_safety_history.csv` – Stores safety analysis history.
- `milestone2_incident_log.csv` – Stores reviewed incident records.

## 6. Expected Outcome

The system provides an organized approach to construction worker safety monitoring through PPE compliance detection, safety alerts, incident tracking and dashboard-based analytics.

## 7. How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run milestone2_dashboardnew.py
```

---

**Project:** BuildSure AI – Agentic AI for Safety Monitoring with Construction Risk Analytics

**Milestone:** 2 – Safety Intelligence & Worker Protection
