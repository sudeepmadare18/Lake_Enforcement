import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter

st.set_page_config(page_title="AI Lake Enforcement System", page_icon="🌊", layout="wide")

st.title("🌊 AI-Based Lake Enforcement System")
st.caption("Detects pollution, floating waste, algae and encroachment from lake images "
           "and supports authority verification and enforcement action.")

for key in ["alerts", "cases"]:
    if key not in st.session_state:
        st.session_state[key] = []

# ---------------- Helpers ----------------
def load_image(file, max_size=800):
    img = Image.open(file).convert("RGB")
    img.thumbnail((max_size, max_size))
    return img


def water_mask_from(img, whole_image=False):
    arr = np.array(img)
    if whole_image:
        return np.ones(arr.shape[:2], dtype=bool)
    hsv = np.array(img.convert("HSV")).astype(int)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = (h >= 10) & (h <= 185) & (s >= 25) & (v >= 25)
    if mask.mean() < 0.05:
        mask = np.ones(arr.shape[:2], dtype=bool)
    return mask


def analyze(img, water):
    arr = np.array(img)
    hsv = np.array(img.convert("HSV")).astype(int)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total = max(int(water.sum()), 1)

    algae = water & (h >= 35) & (h <= 71) & (s >= 60)
    murky = water & (h >= 10) & (h < 35) & (s >= 40) & (v >= 60)

    gray = img.convert("L")
    blur = gray.filter(ImageFilter.GaussianBlur(radius=12))
    diff = np.abs(np.array(gray).astype(int) - np.array(blur).astype(int))
    floating = water & (diff > 35)

    return {
        "water_pct": water.mean() * 100,
        "algae_pct": algae.sum() / total * 100,
        "murky_pct": murky.sum() / total * 100,
        "float_pct": floating.sum() / total * 100,
        "algae": algae, "murky": murky, "floating": floating,
        "brightness": float(np.array(gray)[water].mean()) if water.any() else 0.0,
    }


def overlay(img, masks_colors):
    arr = np.array(img).copy()
    for mask, color in masks_colors:
        arr[mask] = (0.4 * arr[mask] + 0.6 * np.array(color)).astype(np.uint8)
    return arr


def new_alert(tag, lake, source, violation, severity, value, action):
    return {
        "Alert ID": f"LK-{int(time.time())}-{tag}",
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Lake": lake, "Source": source, "Violation": violation,
        "Severity": severity, "Evidence": value,
        "Recommended Action": action, "Status": "Pending",
    }

# ---------------- Sidebar ----------------
st.sidebar.header("🏞️ Lake Profile")
lake_name = st.sidebar.text_input("Lake Name", "Sample Lake")
location = st.sidebar.text_input("Location", "Bengaluru, India")
latitude = st.sidebar.number_input("Latitude", value=12.9716, format="%.4f")
longitude = st.sidebar.number_input("Longitude", value=77.5946, format="%.4f")

st.sidebar.header("⚙️ Detection Settings")
source = st.sidebar.selectbox("Monitoring Source", ["Drone Image", "CCTV Camera", "Satellite Image"])
whole_image = st.sidebar.checkbox("Treat whole image as water", value=False)
algae_thr = st.sidebar.slider("Algae alert threshold (%)", 1, 50, 10)
waste_thr = st.sidebar.slider("Floating-object threshold (%)", 1, 30, 3)
murky_thr = st.sidebar.slider("Murky-water threshold (%)", 1, 80, 30)
enc_thr = st.sidebar.slider("Encroachment threshold (%)", 1, 50, 10)

st.sidebar.header("📡 IoT Sensors (simulated)")
ph = st.sidebar.slider("pH", 0.0, 14.0, 7.2, 0.1)
turb = st.sidebar.slider("Turbidity (NTU)", 0, 100, 25)
do = st.sidebar.slider("Dissolved Oxygen (mg/L)", 0.0, 15.0, 6.5, 0.1)
temp = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 27.0, 0.5)
level = st.sidebar.slider("Water Level (%)", 0, 100, 78)

# ---------------- Upload ----------------
c1, c2 = st.columns(2)
with c1:
    current_file = st.file_uploader("📤 Upload CURRENT lake image", type=["jpg", "jpeg", "png"])
with c2:
    reference_file = st.file_uploader("🗺️ Upload REFERENCE image (optional, for encroachment)",
                                      type=["jpg", "jpeg", "png"])

if current_file is None:
    st.info("Upload a lake image to start the analysis.")
    st.stop()

# ---------------- Analysis ----------------
img = load_image(current_file)
water = water_mask_from(img, whole_image)
m = analyze(img, water)

enc_pct = 0.0
ref_img = None
lost_mask = None
if reference_file is not None:
    ref_img = load_image(reference_file)
    ref_resized = ref_img.resize(img.size)
    ref_water = water_mask_from(ref_resized, whole_image)
    ref_area = ref_water.sum()
    lost_mask = ref_water & ~water
    if ref_area > 0:
        enc_pct = max(0.0, (ref_water.sum() - water.sum()) / ref_area * 100)

# Sensor checks
sensor_issues = []
if ph < 6.5 or ph > 8.5:
    sensor_issues.append(("Abnormal pH", "Medium", f"pH {ph} (normal 6.5-8.5)", "Validate sensor and inspect for discharge"))
if turb > 50:
    sensor_issues.append(("High Turbidity", "Medium", f"{turb} NTU (limit 50)", "Check sediment inflow / construction runoff"))
if do < 4:
    sensor_issues.append(("Low Dissolved Oxygen", "High", f"{do} mg/L (min 4)", "Check for sewage or organic pollution"))
if temp > 35:
    sensor_issues.append(("High Water Temperature", "Medium", f"{temp} °C", "Monitor algal growth risk"))
if level < 30:
    sensor_issues.append(("Low Water Level", "Medium", f"{level}%", "Check illegal drainage or extraction"))

# Alerts
alerts = []
if m["algae_pct"] > algae_thr:
    alerts.append(new_alert("ALG", lake_name, source, "Possible Algae Bloom", "High",
                            f"{m['algae_pct']:.1f}% of water area green",
                            "Collect water sample; trace sewage/nutrient inflow"))
if m["float_pct"] > waste_thr:
    alerts.append(new_alert("WST", lake_name, source, "Possible Floating Waste / Dumping", "High",
                            f"{m['float_pct']:.1f}% of water area has floating-object candidates",
                            "Verify on site; deploy cleanup; identify dumping source"))
if m["murky_pct"] > murky_thr:
    alerts.append(new_alert("MUD", lake_name, source, "Sediment / Muddy Discharge", "Medium",
                            f"{m['murky_pct']:.1f}% muddy-colour water",
                            "Inspect nearby construction and inlets"))
if ref_img is not None and enc_pct > enc_thr:
    alerts.append(new_alert("ENC", lake_name, "Change Detection", "Possible Encroachment", "High",
                            f"{enc_pct:.1f}% water-area reduction vs reference",
                            "Check land records; field survey; notify revenue/lake authority"))
for i, (v, sev, val, act) in enumerate(sensor_issues):
    alerts.append(new_alert(f"S{i}", lake_name, "IoT Sensor", v, sev, val, act))
if not alerts:
    alerts.append(new_alert("OK", lake_name, source, "No Major Violation Detected", "Low",
                            "All indicators within thresholds", "Continue routine monitoring"))

# Risk score (weighted)
sensor_score = min(len(sensor_issues) * 25, 100)
risk = min(100.0, round(
    0.30 * min(m["float_pct"] * 6, 100) +
    0.25 * min(m["algae_pct"] * 3, 100) +
    0.15 * min(m["murky_pct"] * 1.5, 100) +
    0.20 * min(enc_pct * 3, 100) +
    0.10 * sensor_score, 1))
level_txt = "HIGH" if risk >= 60 else "MEDIUM" if risk >= 30 else "LOW"

# ---------------- Dashboard ----------------
st.header("📊 Lake Monitoring Dashboard")
a, b, c, d = st.columns(4)
a.metric("Risk Score", f"{risk}/100", level_txt)
b.metric("Algae Coverage", f"{m['algae_pct']:.1f}%")
c.metric("Floating Objects", f"{m['float_pct']:.1f}%")
d.metric("Active Alerts", len([x for x in alerts if x["Severity"] != "Low"]))
e, f, g, h = st.columns(4)
e.metric("Water Area in Image", f"{m['water_pct']:.1f}%")
f.metric("Muddy Water", f"{m['murky_pct']:.1f}%")
g.metric("Encroachment", f"{enc_pct:.1f}%" if ref_img is not None else "No reference")
h.metric("Water Level", f"{level}%")

tabs = st.tabs(["🔍 Image Analysis", "🏗️ Encroachment", "🚨 Alerts", "📡 Sensors",
                "⚖️ Enforcement Workflow", "📄 Report & Map", "ℹ️ How It Works"])

with tabs[0]:
    x, y, z = st.columns(3)
    x.image(img, caption="Uploaded lake image", use_container_width=True)
    y.image((water * 255).astype(np.uint8), caption="Estimated water region", use_container_width=True)
    z.image(overlay(img, [(m["murky"], (150, 90, 30)), (m["algae"], (0, 255, 0)),
                          (m["floating"], (255, 0, 0))]),
            caption="Green = algae | Red = floating objects | Brown = muddy", use_container_width=True)
    st.bar_chart(pd.DataFrame({"Indicator": ["Algae", "Floating objects", "Muddy water", "Encroachment"],
                               "Percent": [m["algae_pct"], m["float_pct"], m["murky_pct"], enc_pct]}
                              ).set_index("Indicator"))

with tabs[1]:
    if ref_img is None:
        st.info("Upload an older reference image of the same lake and view to enable change detection.")
    else:
        p, q, r = st.columns(3)
        p.image(ref_img.resize(img.size), caption="Reference", use_container_width=True)
        q.image(img, caption="Current", use_container_width=True)
        r.image(overlay(img, [(lost_mask, (255, 0, 0))]), caption="Red = water lost", use_container_width=True)
        st.metric("Water-area reduction", f"{enc_pct:.1f}%")
        st.caption("Works best when both images are from the same camera position or satellite tile.")

with tabs[2]:
    for al in alerts:
        text = (f"**{al['Violation']}** ({al['Severity']})  \n"
                f"ID: {al['Alert ID']} | Source: {al['Source']}  \n"
                f"Evidence: {al['Evidence']}  \nAction: {al['Recommended Action']}")
        if al["Severity"] == "High":
            st.error(text)
        elif al["Severity"] == "Medium":
            st.warning(text)
        else:
            st.success(text)
    if st.button("💾 Save these alerts to case log"):
        st.session_state.alerts.extend(alerts)
        st.success("Saved.")

with tabs[3]:
    s = st.columns(5)
    s[0].metric("pH", ph)
    s[1].metric("Turbidity", f"{turb} NTU")
    s[2].metric("DO", f"{do} mg/L")
    s[3].metric("Temp", f"{temp} °C")
    s[4].metric("Level", f"{level}%")
    st.progress(level / 100)
    if sensor_issues:
        for v, sev, val, act in sensor_issues:
            st.warning(f"{v}: {val} → {act}")
    else:
        st.success("All sensor readings are within limits.")
    st.caption("Sensor values are simulated for the prototype; real deployment would use IoT probes.")

with tabs[4]:
    st.subheader("Authority verification and action")
    if not st.session_state.alerts:
        st.info("Save alerts from the Alerts tab first.")
    else:
        ids = [x["Alert ID"] for x in st.session_state.alerts]
        sel = st.selectbox("Select alert", ids)
        decision = st.selectbox("Decision", ["Verified", "Rejected (false alarm)", "Action Taken"])
        officer = st.text_input("Officer name", "Lake Officer")
        remarks = st.text_area("Remarks", "Field inspection scheduled.")
        if st.button("Update case"):
            st.session_state.cases.append({
                "Case ID": f"CASE-{int(time.time())}", "Alert ID": sel, "Decision": decision,
                "Officer": officer, "Remarks": remarks,
                "Updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            for x in st.session_state.alerts:
                if x["Alert ID"] == sel:
                    x["Status"] = decision
            st.success("Case updated.")
        st.dataframe(pd.DataFrame(st.session_state.alerts), use_container_width=True)
        if st.session_state.cases:
            st.subheader("Case log")
            st.dataframe(pd.DataFrame(st.session_state.cases), use_container_width=True)

with tabs[5]:
    st.markdown(f"**Lake:** {lake_name}  \n**Location:** {location} ({latitude}, {longitude})  \n"
                f"**Source:** {source}  \n**Risk:** {risk}/100 ({level_txt})  \n"
                f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), zoom=12)
    report = pd.DataFrame(st.session_state.alerts + alerts)
    st.download_button("⬇️ Download enforcement report (CSV)", report.to_csv(index=False).encode(),
                       file_name=f"lake_report_{int(time.time())}.csv", mime="text/csv")

with tabs[6]:
    st.markdown("""
**Pipeline:** Image (drone / CCTV / satellite) → water-region estimation → algae, muddy-water and
floating-object analysis → optional reference comparison for encroachment → sensor rules →
weighted risk score → evidence-based alert → authority verification → action and case log → report.

**Risk score:** 30% floating waste, 25% algae, 20% encroachment, 15% muddy water, 10% sensor issues.

**Limitations (be honest in your seminar):** this prototype uses colour and texture image processing,
not a trained deep-learning model, and sensor data is simulated. Alerts are *suspected* violations
that need human verification. Production system: YOLOv8 trained on floating-waste datasets,
segmentation models for the lake boundary, satellite NDWI for encroachment, and real IoT sensors.
""")
