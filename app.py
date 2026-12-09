import io, os, time, zipfile
import requests
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

MODEL_URL = "https://github.com/ujwaltanigundala-stack/orca-marine-detector/releases/download/v1.0/best.zip"
MODEL_PATH = "best.pt"

st.set_page_config(page_title="ORCA Marine Species Detector", page_icon="🐠", layout="wide")
st.title("🐠 ORCA Marine Species Detector (YOLO26m)")
st.caption("Upload an underwater image to detect marine organisms across 24 ORCA taxonomic classes.")

conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.45, 0.05)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading trained YOLO26m model (first boot only)..."):
            r = requests.get(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=True, timeout=120)
            r.raise_for_status()
            raw_file = "downloaded_model.bin"
            with open(raw_file, "wb") as f:
                f.write(r.content)

            # Handle both cases: a zip containing best.pt OR a .pt file renamed to .zip
            extracted = False
            if zipfile.is_zipfile(raw_file):
                with zipfile.ZipFile(raw_file, "r") as z:
                    pt_files = [n for n in z.namelist() if n.endswith(".pt")]
                    if pt_files:
                        with z.open(pt_files[0]) as src, open(MODEL_PATH, "wb") as dst:
                            dst.write(src.read())
                        extracted = True
            if not extracted:
                os.replace(raw_file, MODEL_PATH)
            elif os.path.exists(raw_file):
                os.remove(raw_file)

    return YOLO(MODEL_PATH)

model = load_model()
uploaded_file = st.file_uploader("Upload an underwater image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    with st.spinner("Detecting marine species..."):
        t0 = time.perf_counter()
        res = model.predict(source=image, imgsz=640, conf=conf_thresh, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

    annotated_pil = Image.fromarray(res.plot()[:, :, ::-1])
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader(f"Detections ({len(res.boxes)} found · {elapsed_ms:.0f} ms)")
        st.image(annotated_pil, use_container_width=True)

    if len(res.boxes) > 0:
        rows = [
            {
                "Marine Class": res.names[int(b.cls[0])],
                "Confidence (%)": round(float(b.conf[0]) * 100, 1),
                "Bounding Box [x1, y1, x2, y2]": str([round(v, 1) for v in b.xyxy[0].tolist()]),
            }
            for b in res.boxes
        ]
        st.subheader("📋 Detected Organisms")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        buf = io.BytesIO()
        annotated_pil.save(buf, format="PNG")
        st.download_button("⬇️ Download Annotated Image", buf.getvalue(), "orca_detected.png", "image/png")
    else:
        st.info("No organisms detected at this confidence threshold. Try lowering the slider on the left.")
