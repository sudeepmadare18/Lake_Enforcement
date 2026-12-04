# 🌊 AI-Based Lake Enforcement System

A Streamlit web app that screens lake images and simulated sensor data for signs
of pollution and illegal activity, generates evidence-based alerts, and supports
an authority verification workflow.

**Live app:** `https://lakeenforcement-ks4ht4y6z3ib2qg73y962e.streamlit.app/`
**Source code:** this GitHub repository

> **Prototype status:** Academic proof of concept. Image analysis uses colour and
> brightness rules, not a trained deep-learning model. Sensor values are
> simulated. Alerts are suspected violations that need human verification.

---

## 1. Problem Statement

Lakes are degraded by algae growth, sewage and sediment discharge, and floating
waste dumping. Manual inspection is slow, periodic and hard to document.
Authorities need a faster way to screen lakes, prioritise inspections and keep
a record of action taken.

## 2. Objectives

- Screen an uploaded lake image for algae, muddy water and suspected floating waste.
- Combine image findings with simulated water-quality sensor readings.
- Calculate a risk score and risk level.
- Generate alerts with severity, evidence and a recommended action.
- Let an authority verify, reject or record action on each alert.
- Show the lake on a map and provide a downloadable report.

## 3. Features

| Module | What it does |
|---|---|
| Lake profile | Lake name, location, latitude and longitude |
| Image upload | Drone, CCTV or satellite-style lake image |
| Algae analysis | Estimates green-dominant pixel coverage |
| Water clarity | Clarity score from image brightness |
| Sediment analysis | Estimates muddy-coloured pixel coverage |
| Waste screening | Flags dark regions as suspected floating waste |
| Detection overlay | Highlights flagged regions on the image |
| IoT simulation | Sliders for pH, turbidity, temperature, dissolved oxygen, water level |
| Risk engine | Combines image and sensor indicators into a 0-100 score |
| Alerts | High, Medium and Low alerts with recommended actions |
| Case workflow | Verify, Reject, or Mark Action Taken, with a case log |
| Report and map | Location map and downloadable CSV report |

## 4. Workflow

```text
Lake image + simulated sensor values
            |
Image analysis (algae, clarity, sediment, suspected waste)
            |
Sensor rule checks
            |
Risk score and risk level
            |
Alerts with severity and recommended action
            |
Authority review (verify / reject / action taken)
            |
Case log and CSV report
```

## 5. Methodology

**Image analysis** uses NumPy on the uploaded image:

- Algae: pixels where green is clearly higher than red and blue.
- Clarity: derived from the average image brightness.
- Sediment: pixels where red and green clearly exceed blue.
- Floating waste: pixels darker than a brightness threshold.
- Each indicator is shown as a percentage of the image, and sensitivity sliders
  change the alert thresholds.

**Sensor rules**

| Parameter | Alert condition |
|---|---|
| pH | Below 6.5 or above 8.5 |
| Turbidity | Above 50 NTU |
| Dissolved oxygen | Below 4 mg/L |
| Water level | Below 40% |

**Risk levels**

| Score | Level |
|---|---|
| 0-39 | Low |
| 40-69 | Medium |
| 70-100 | High |

## 6. Technology

- Python
- Streamlit (interface, tabs, map, downloads)
- NumPy (image analysis)
- Pillow (image loading)
- Pandas (tables and CSV export)
- GitHub (version control) and Streamlit Community Cloud (hosting)

## 7. Repository Structure

```text
lake_enforcement/
├── app.py            # Streamlit application
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation
```

`requirements.txt`:

```text
streamlit
numpy
pillow
pandas
```

## 8. Deployment (GitHub + Streamlit Community Cloud)

1. Keep `app.py`, `requirements.txt` and `README.md` in the root of the GitHub repository.
2. Open Streamlit Community Cloud and sign in with GitHub.
3. Click **Create app** and choose this repository.
4. Set the branch to `main` and the main file path to `app.py`.
5. Click **Deploy**.

**Updating the app:** edit `app.py` on GitHub and commit. Streamlit redeploys
automatically within a minute or two. If it does not, open the app, choose
**Manage app**, then **Reboot app**.

## 9. How to Use the App

1. Enter the lake name, location and coordinates in the sidebar.
2. Choose the monitoring source and set the sensitivity sliders.
3. Set the simulated sensor values.
4. Upload a lake image.
5. Review the dashboard, detection overlay and alerts.
6. Click **Verify**, **Reject** or **Mark Action Taken** on each alert.
7. Open **Report & Map** to view the map and download the CSV report.

**Suggested demo images:** a green algae lake, a muddy lake, and a lake with
floating bottles or dark debris.

## 10. Limitations

- Detection is rule-based on colour and brightness. It is not a trained model
  and has not been validated on a labelled dataset.
- Shadows, reflections, dark water and vegetation can cause false alerts.
- Sensor values are manual simulations, not live IoT data.
- Encroachment and change detection are not part of this version.
- Alerts and the case log live in session memory and reset when the page refreshes.
- Results support inspection decisions only and do not replace field verification.

## 11. Future Work

- Train a YOLOv8 model on a floating-waste dataset such as FloW-Img and report
  precision, recall and mAP.
- Add water segmentation and reference-vs-current encroachment detection.
- Connect real IoT sensors with anomaly detection.
- Add a database, user roles and PDF reports.
- Add geo-tagged evidence and drone or CCTV feeds.

## 12. Disclaimer

For educational use. All detections are indicative and must be confirmed by
field inspection before any enforcement action.
