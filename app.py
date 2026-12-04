import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import ndimage

st.set_page_config(page_title="Lake Encroachment Detector", layout="wide")
st.title("🌊 Lake Encroachment Detector")
st.caption("Compare two satellite images using NDWI to find lost water area.")


def ndwi(green, nir):
    green, nir = green.astype("float32"), nir.astype("float32")
    return (green - nir) / (green + nir + 1e-9)


def read_tif(file):
    import rasterio
    from rasterio.io import MemoryFile
    with MemoryFile(file.read()) as mem:
        with mem.open() as src:
            g, n = src.read(1), src.read(2)
            return g, n, abs(src.transform.a)


def make_demo(size=300, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:size, :size]
    lake = ((x - 150) ** 2 / 110**2 + (y - 150) ** 2 / 80**2) < 1
    green_b = np.where(lake, 0.30, 0.10) + rng.normal(0, 0.01, (size, size))
    nir_b = np.where(lake, 0.05, 0.35) + rng.normal(0, 0.01, (size, size))
    green_a, nir_a = green_b.copy(), nir_b.copy()
    for cx, cy, r in [(75, 150, 22), (200, 90, 15), (190, 215, 18)]:
        fill = ((x - cx) ** 2 + (y - cy) ** 2) < r**2
        green_a[fill & lake], nir_a[fill & lake] = 0.10, 0.35
    return green_b, nir_b, green_a, nir_a, 10.0


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
mode = st.sidebar.radio("Data source", ["Demo data", "Upload GeoTIFFs"])
threshold = st.sidebar.slider("NDWI water threshold", -0.2, 0.5, 0.05, 0.01)
min_ha = st.sidebar.number_input("Ignore changes smaller than (ha)", 0.0, 10.0, 0.1)
pixel_m = st.sidebar.number_input("Pixel size (m)", 1.0, 100.0, 10.0)

if mode == "Demo data":
    gb, nb, ga, na, px = make_demo()
else:
    f1 = st.file_uploader("BEFORE image (band1=Green, band2=NIR)", type=["tif", "tiff"])
    f2 = st.file_uploader("AFTER image (same area & size)", type=["tif", "tiff"])
    if not (f1 and f2):
        st.info("Upload both images, or switch to Demo data.")
        st.stop()
    gb, nb, px = read_tif(f1)
    ga, na, _ = read_tif(f2)
    if gb.shape != ga.shape:
        st.error("Images must have the same dimensions.")
        st.stop()
    pixel_m = px if px > 0.5 else pixel_m

# ---------------- Processing ----------------
ndwi_b, ndwi_a = ndwi(gb, nb), ndwi(ga, na)
water_b, water_a = ndwi_b >= threshold, ndwi_a >= threshold
lost = water_b & ~water_a
lost = ndimage.binary_opening(lost, structure=np.ones((3, 3)))

ha_per_px = (pixel_m**2) / 10_000
labels, n = ndimage.label(lost)
rows = []
for i in range(1, n + 1):
    ys, xs = np.where(labels == i)
    area = len(ys) * ha_per_px
    if area >= min_ha:
        rows.append({"id": i, "area_ha": round(area, 2),
                     "centroid_x": int(xs.mean()), "centroid_y": int(ys.mean())})
df = pd.DataFrame(rows)
if not df.empty:
    df["severity"] = pd.cut(df["area_ha"], [0, 1, 5, np.inf],
                            labels=["Low", "Medium", "High"])
    df = df.sort_values("area_ha", ascending=False).reset_index(drop=True)
    keep = df["id"].tolist()
    lost = np.isin(labels, keep)
else:
    lost = np.zeros_like(lost)

# ---------------- Metrics ----------------
area_b, area_a = water_b.sum() * ha_per_px, water_a.sum() * ha_per_px
c1, c2, c3, c4 = st.columns(4)
c1.metric("Water before (ha)", f"{area_b:.1f}")
c2.metric("Water after (ha)", f"{area_a:.1f}", f"{area_a - area_b:.1f}")
c3.metric("Loss %", f"{(area_b - area_a) / max(area_b, 1e-9) * 100:.1f}%")
c4.metric("Hotspots", len(df))

# ---------------- Maps ----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(ndwi_b, cmap="Blues"); ax[0].set_title("NDWI - Before")
ax[1].imshow(ndwi_a, cmap="Blues"); ax[1].set_title("NDWI - After")
overlay = np.zeros((*lost.shape, 4))
overlay[water_a] = [0.2, 0.5, 1, 0.6]
overlay[lost] = [1, 0, 0, 0.9]
ax[2].imshow(overlay); ax[2].set_title("Red = possible encroachment")
for a in ax:
    a.axis("off")
st.pyplot(fig)

# ---------------- Report ----------------
st.subheader("Hotspot report")
if df.empty:
    st.success("No significant encroachment detected.")
else:
    st.dataframe(df, use_container_width=True)
    st.download_button("Download CSV", df.to_csv(index=False), "encroachment_report.csv")

st.warning("Satellite change is only an indicator. Verify with land records and field inspection.")
