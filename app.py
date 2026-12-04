import hashlib
import os
import tempfile
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

try:
    from scipy import ndimage as ndi
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

try:
    from sklearn.ensemble import IsolationForest
    HAS_SK = True
except Exception:
    HAS_SK = False

try:
    from fpdf import FPDF
    HAS_PDF = True
except Exception:
    HAS_PDF = False

st.set_page_config(page_title="AI Lake Enforcement System", page_icon="🌊", layout="wide")
st.title("🌊 AI-Based Lake Enforcement System")
st.caption("Multi-source lake monitoring: water segmentation, floating-waste detection, pollution analysis, "
           "encroachment change detection, sensor anomaly detection, risk scoring and an enforcement case workflow.")

for k in ["alerts", "cases", "audit"]:
    if k not in st.session_state:
        st.session_state[k] = []


def log_audit(event):
    st.session_state.audit.append({"Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Event": event})


# ---------------- Image helpers ----------------
def load_image(file, max_size=800):
    img = Image.open(file).convert("RGB")
    orig_w = img.size[0]
    img.thumbnail((max_size, max_size))
    return img, orig_w / img.size[0]


def to_bool(mask_img):
    return np.array(mask_img) > 127


def to_img(mask):
    return Image.fromarray((mask * 255).astype(np.uint8))


def morph_close(mask, k=5):
    im = to_img(mask).filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    return to_bool(im)


def morph_open(mask, k=5):
    im = to_img(mask).filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    return to_bool(im)


def erode(mask, k=15):
    return to_bool(to_img(mask).filter(ImageFilter.MinFilter(k)))


def segment_water(img, method, ndwi_thr, whole):
    arr = np.array(img).astype(float)
    if whole:
        return np.ones(arr.shape[:2], dtype=bool), None
    ndwi = None
    if method == "Satellite false-colour (NIR in red channel, NDWI)":
        g, nir = arr[:, :, 1], arr[:, :, 0]
        ndwi = (g - nir) / (g + nir + 1e-6)
        mask = ndwi > ndwi_thr
    else:
        hsv = np.array(img.convert("HSV")).astype(int)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        mask = (h >= 10) & (h <= 185) & (s >= 25) & (v >= 25)
    mask = morph_open(morph_close(mask, 5), 5)
    if HAS_SCIPY and mask.any():
        lab, n = ndi.label(mask)
        if n > 0:
            sizes = ndi.sum(mask, lab, range(1, n + 1))
            keep = [i + 1 for i, sz in enumerate(sizes) if sz >= 0.02 * mask.size]
            if keep:
                mask = np.isin(lab, keep)
    if mask.mean() < 0.03:
        mask = np.ones(arr.shape[:2], dtype=bool)
    return mask, ndwi


def analyze(img, water, contrast_thr, min_blob):
    hsv = np.array(img.convert("HSV")).astype(int)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total = max(int(water.sum()), 1)
    algae = water & (h >= 35) & (h <= 71) & (s >= 60)
    murky = water & (h >= 10) & (h < 35) & (s >= 40) & (v >= 60)

    gray = img.convert("L")
    blur = gray.filter(ImageFilter.GaussianBlur(radius=12))
    diff = np.abs(np.array(gray).astype(int) - np.array(blur).astype(int))
    interior = erode(water, 15)
    floating = interior & (diff > contrast_thr)

    boxes = []
    if HAS_SCIPY and floating.any():
        lab, n = ndi.label(floating)
        for i, sl in enumerate(ndi.find_objects(lab)):
            if sl is None:
                continue
            area = int((lab[sl] == i + 1).sum())
            if area >= min_blob:
                y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
                boxes.append((x0, y0, x1, y1, area))
        boxes = sorted(boxes, key=lambda b: -b[4])[:60]
    return {
        "water_pct": water.mean() * 100,
        "algae_pct": algae.sum() / total * 100,
        "murky_pct": murky.sum() / total * 100,
        "float_pct": floating.sum() / total * 100,
        "algae": algae, "murky": murky, "floating": floating, "boxes": boxes,
    }


def overlay(img, layers):
    arr = np.array(img).copy()
    for mask, color in layers:
        arr[mask] = (0.4 * arr[mask] + 0.6 * np.array(color)).astype(np.uint8)
    return arr


def draw_boxes(img, boxes, color=(255, 0, 0)):
    out = img.copy()
    d = ImageDraw.Draw(out)
    for b in boxes:
        d.rectangle([b[0], b[1], b[2], b[3]], outline=color, width=2)
    return out


# ---------------- Optional YOLO ----------------
@st.cache_resource(show_spinner=False)
def load_yolo(path):
    from ultralytics import YOLO
    return YOLO(path)


def run_yolo(img, weights_path, conf):
    model = load_yolo(weights_path)
    res = model.predict(img, conf=conf, verbose=False)[0]
    out = []
    for b in res.boxes:
        name = model.names[int(b.cls[0])]
        out.append((name, float(b.conf[0]), [float(x) for x in b.xyxy[0]]))
    return out


# ---------------- Sensors ----------------
def sensor_anomaly(current):
    rng = np.random.default_rng(42)
    hist = np.column_stack([
        rng.normal(7.2, 0.2, 48), rng.normal(25, 5, 48),
        rng.normal(7.0, 0.5, 48), rng.normal(27, 1.0, 48)])
    if HAS_SK:
        model = IsolationForest(contamination=0.05, random_state=42).fit(hist)
        sc = model.decision_function(np.array([current]))[0]
        return float(np.clip((0.05 - sc) * 250, 0, 100)), hist, "Isolation Forest"
    z = np.abs((np.array(current) - hist.mean(0)) / (hist.std(0) + 1e-6))
    return float(np.clip((z.max() - 2) * 25, 0, 100)), hist, "Z-score"


# ---------------- Alerts ----------------
def new_alert(tag, lake, source, violation, severity, evidence, action, conf, ev_hash):
    return {
        "Alert ID": f"LK-{int(time.time())}-{tag}",
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Lake": lake, "Source": source, "Violation": violation, "Severity": severity,
        "Confidence": round(conf, 2), "Evidence": evidence, "Recommended Action": action,
        "Evidence Hash": ev_hash, "Status": "Pending",
    }


def make_pdf(lake, loc, risk, level_txt, alerts_df, cases_df):
    def s(t):
        return str(t).encode("latin-1", "replace").decode("latin-1")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, s("Lake Enforcement Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for line in [f"Lake: {lake}", f"Location: {loc}", f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
                 f"Risk score: {risk}/100 ({level_txt})"]:
        pdf.cell(0, 7, s(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Alerts", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for _, r in alerts_df.iterrows():
        txt = (f"{r['Alert ID']} | {r['Severity']} | {r['Violation']} | conf {r['Confidence']} | "
               f"{r['Evidence']} | Action: {r['Recommended Action']} | Status: {r['Status']}")
        pdf.multi_cell(0, 5, s(txt), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
    if len(cases_df):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Case log", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        for _, r in cases_df.iterrows():
            pdf.multi_cell(0, 5, s(f"{r['Case ID']} | {r['Alert ID']} | {r['Decision']} | "
                                   f"{r['Officer']} | {r['Remarks']} | {r['Updated']}"),
                           new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4, s("Alerts are AI-suspected violations and require human verification."),
                   new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ---------------- Sidebar ----------------
st.sidebar.header("🏞️ Lake Profile")
lake_name = st.sidebar.text_input("Lake Name", "Sample Lake")
location = st.sidebar.text_input("Location", "Bengaluru, India")
latitude = st.sidebar.number_input("Latitude", value=12.9716, format="%.4f")
longitude = st.sidebar.number_input("Longitude", value=77.5946, format="%.4f")
source = st.sidebar.selectbox("Monitoring Source", ["Drone Image", "CCTV Camera", "Satellite Image"])
gsd = st.sidebar.number_input("Ground resolution (metres per pixel, original image)", value=1.0, min_value=0.01)

st.sidebar.header("🧠 AI Settings")
seg_method = st.sidebar.selectbox("Water segmentation", [
    "Colour (HSV)", "Satellite false-colour (NIR in red channel, NDWI)"])
ndwi_thr = st.sidebar.slider("NDWI threshold", -0.5, 0.5, 0.0, 0.05)
whole_image = st.sidebar.checkbox("Treat whole image as water", value=False)
contrast_thr = st.sidebar.slider("Floating-object contrast", 15, 80, 35)
min_blob = st.sidebar.slider("Minimum object size (pixels)", 5, 300, 25)
use_yolo = st.sidebar.checkbox("Use YOLOv8 detector (needs ultralytics)", value=False)
yolo_conf = st.sidebar.slider("YOLO confidence", 0.10, 0.90, 0.35, 0.05)
weights_file = st.sidebar.file_uploader("Custom YOLO weights (.pt, optional)", type=["pt"])

st.sidebar.header("🚨 Thresholds")
algae_thr = st.sidebar.slider("Algae (%)", 1, 50, 10)
waste_thr = st.sidebar.slider("Floating objects (%)", 1, 30, 3)
murky_thr = st.sidebar.slider("Muddy water (%)", 1, 80, 30)
enc_thr = st.sidebar.slider("Encroachment (%)", 1, 50, 10)

st.sidebar.header("📡 IoT Sensors (simulated)")
ph = st.sidebar.slider("pH", 0.0, 14.0, 7.2, 0.1)
turb = st.sidebar.slider("Turbidity (NTU)", 0, 100, 25)
do = st.sidebar.slider("Dissolved Oxygen (mg/L)", 0.0, 15.0, 6.5, 0.1)
temp = st.sidebar.slider("Temperature (C)", 0.0, 50.0, 27.0, 0.5)
level = st.sidebar.slider("Water Level (%)", 0, 100, 78)

# ---------------- Upload ----------------
u1, u2, u3 = st.columns(3)
with u1:
    current_file = st.file_uploader("📤 CURRENT image", type=["jpg", "jpeg", "png"])
with u2:
    reference_file = st.file_uploader("🗺️ REFERENCE image (encroachment)", type=["jpg", "jpeg", "png"])
with u3:
    gt_file = st.file_uploader("✅ Ground-truth water mask (evaluation)", type=["png", "jpg", "jpeg"])

if current_file is None:
    st.info("Upload a current lake image to start. Add a reference image for encroachment and a ground-truth mask for evaluation.")
    st.stop()

# ---------------- Processing ----------------
raw_bytes = current_file.getvalue()
ev_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
img, scale = load_image(current_file)
water, ndwi = segment_water(img, seg_method, ndwi_thr, whole_image)
m = analyze(img, water, contrast_thr, min_blob)
eff_res = gsd * scale
water_ha = water.sum() * eff_res ** 2 / 10000

yolo_dets, yolo_msg = [], None
if use_yolo:
    try:
        wpath = "yolov8n.pt"
        if weights_file is not None:
            tmp = os.path.join(tempfile.gettempdir(), "custom_lake.pt")
            with open(tmp, "wb") as fh:
                fh.write(weights_file.getvalue())
            wpath = tmp
        yolo_dets = run_yolo(img, wpath, yolo_conf)
        if weights_file is None:
            keep = {"bottle", "cup", "boat", "person", "backpack", "handbag", "suitcase"}
            yolo_dets = [d for d in yolo_dets if d[0] in keep]
    except Exception as e:
        yolo_msg = f"YOLO unavailable: {e}"

enc_pct, lost_mask, ref_img, ref_water, enc_ha = 0.0, None, None, None, 0.0
if reference_file is not None:
    ref_img, _ = load_image(reference_file)
    ref_img = ref_img.resize(img.size)
    ref_water, _ = segment_water(ref_img, seg_method, ndwi_thr, whole_image)
    lost_mask = ref_water & ~water
    if ref_water.sum() > 0:
        enc_pct = max(0.0, (ref_water.sum() - water.sum()) / ref_water.sum() * 100)
    enc_ha = lost_mask.sum() * eff_res ** 2 / 10000

sensor_vals = [ph, turb, do, temp]
sensor_score, hist, sensor_method = sensor_anomaly(sensor_vals)
rules = []
if ph < 6.5 or ph > 8.5:
    rules.append((
        "Abnormal pH",
        "Medium",
        f"pH {ph} (normal 6.5-8.5)",
        "Validate sensor; inspect for discharge"
    ))

if turb > 50:
    rules.append((
        "High Turbidity",
        "Medium",
        f"{turb} NTU (limit 50)",
        "Check sediment inflow and runoff"
    ))

if do < 4:
    rules.append((
        "Low Dissolved Oxygen",
        "High",
        f"{do} mg/L (min 4)",
        "Check sewage or organic pollution"
    ))

if temp > 35:
    rules.append((
        "High Water Temperature",
        "Medium",
        f"{temp} C",
        "Monitor algal growth risk"
    ))

if level < 30:
    rules.append((
        "Low Water Level",
        "Medium",
        f"{level}%",
        "Check illegal drainage or extraction"
    ))
