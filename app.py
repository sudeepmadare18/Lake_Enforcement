import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="Lake Encroachment Detector", page_icon="🌊", layout="wide")
st.title("🌊 Lake Encroachment Detector")
st.write("Upload an OLD and a NEW screenshot of the same lake. "
         "The app finds the water in both and shows how much was lost.")


# ---------- helper functions ----------
def make_demo():
    """Draws a fake lake (before) and the same lake with land filled in (after)."""
    before = Image.new("RGB", (400, 300), (120, 150, 90))      # green land
    ImageDraw.Draw(before).ellipse((50, 40, 350, 260), fill=(40, 90, 160))  # blue lake
    after = before.copy()
    d = ImageDraw.Draw(after)
    d.ellipse((60, 110, 120, 170), fill=(120, 150, 90))         # filled spot 1
    d.ellipse((260, 60, 320, 110), fill=(120, 150, 90))         # filled spot 2
    return before, after


def water_mask(img, hex_color, tolerance):
    """True where pixel colour is close to the chosen water colour."""
    target = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)])
    pixels = np.array(img.convert("RGB")).astype(int)
    distance = np.sqrt(((pixels - target) ** 2).sum(axis=2))
    return distance < tolerance


# ---------- sidebar ----------
st.sidebar.header("Settings")
use_demo = st.sidebar.checkbox("Use demo images", value=True)
water_color = st.sidebar.color_picker("Water colour of your lake", "#285AA0")
tolerance = st.sidebar.slider("Colour tolerance", 10, 150, 60,
                              help="Higher = more pixels counted as water")
real_area = st.sidebar.number_input("Real lake area in hectares (optional)", 0.0, 100000.0, 0.0)

# ---------- get images ----------
if use_demo:
    old_img, new_img = make_demo()
    water_color = "#285AA0"
else:
    c1, c2 = st.columns(2)
    f_old = c1.file_uploader("OLD image", type=["png", "jpg", "jpeg"])
    f_new = c2.file_uploader("NEW image", type=["png", "jpg", "jpeg"])
    if not (f_old and f_new):
        st.info("Upload both images, or tick 'Use demo images' in the sidebar.")
        st.stop()
    old_img = Image.open(f_old).convert("RGB")
    new_img = Image.open(f_new).convert("RGB").resize(old_img.size)

# ---------- detection ----------
water_old = water_mask(old_img, water_color, tolerance)
water_new = water_mask(new_img, water_color, tolerance)
lost = water_old & ~water_new            # was water, now not water

old_px, new_px, lost_px = water_old.sum(), water_new.sum(), lost.sum()
lost_pct = lost_px / max(old_px, 1) * 100

# red overlay on the new image
result = np.array(new_img).copy()
result[lost] = [255, 0, 0]

# ---------- show results ----------
col1, col2, col3 = st.columns(3)
col1.image(old_img, caption="OLD image", use_container_width=True)
col2.image(new_img, caption="NEW image", use_container_width=True)
col3.image(result, caption="Red = lost water", use_container_width=True)

st.subheader("Result")
m1, m2, m3 = st.columns(3)
m1.metric("Water pixels (old)", f"{old_px:,}")
m2.metric("Water pixels (new)", f"{new_px:,}")
m3.metric("Lake lost", f"{lost_pct:.1f}%")

if real_area > 0:
    st.metric("Estimated area lost (hectares)", f"{real_area * lost_pct / 100:.2f}")

if lost_pct > 10:
    st.error("⚠️ High loss: possible serious encroachment.")
elif lost_pct > 2:
    st.warning("Moderate loss: needs checking.")
else:
    st.success("Little or no change detected.")

st.caption("Note: this only shows possible encroachment. Seasonal water changes "
           "and cloud or shadow can also cause differences. Verify on the ground.")
