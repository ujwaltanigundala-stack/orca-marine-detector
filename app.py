import hashlib, io, time
from pathlib import Path
import requests
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

RELEASE = "https://github.com/ujwaltanigundala-stack/orca-marine-detector/releases/download/v1.0/"
V2 = "ORCA v2 · 502 labels"
V1 = "ORCA v1 · 24 groups"
MODELS = {
    V2: ("best2.zip", "72bab5d5db0b112e168a5821bbd0bffd96fe511f00ffbaa8b440e2d7997b410a", 502),
    V1: ("best.zip", "ff65dbe0d53aa51b81e7077dec7419d0cbd4180c7a99a24d5b1ded36504383e3", 24),
}

# Scientific -> Common English Name mapping for all 24 ORCA classes
ENGLISH_NAMES = {
    "Teleostei": "Bony Fish",
    "Malacostraca": "Crabs & Lobsters",
    "Elasmobranchii": "Sharks & Rays",
    "Gastropoda": "Sea Snails & Slugs",
    "Actinopterygii": "Ray-Finned Fish",
    "Bivalvia": "Clams & Mussels",
    "Reptilia": "Sea Turtles & Snakes",
    "Hexacorallia": "Hard Corals & Anemones",
    "Aves": "Seabirds",
    "Echinoidea": "Sea Urchins",
    "Octocorallia": "Soft Corals & Sea Fans",
    "Polychaeta": "Marine Bristle Worms",
    "Hydrozoa": "Hydrozoans",
    "Chondrichthyes": "Cartilaginous Fish",
    "Demospongiae": "Sea Sponges",
    "Dipneusti": "Lungfish",
    "Cubozoa": "Box Jellyfish",
    "Hexapoda": "Marine Insects",
    "Ophiuroidea": "Brittle Stars",
    "Coelacanthi": "Coelacanth",
    "Nuda": "Comb Jellies",
    "Petromyzonti": "Lampreys",
    "Ascidiacea": "Sea Squirts",
    "Florideophyceae": "Red Algae",
}

# Disambiguation overrides so Wikipedia always returns the marine biology page
WIKI_OVERRIDES = {
    "Nuda": "Nuda_(ctenophore)",
    "Coelacanthi": "Coelacanth",
}

st.set_page_config(page_title="ORCA Marine Species Detector", page_icon="🐠", layout="wide")
st.title("🐠 ORCA Marine Species Detector (YOLO26m)")
st.caption("Upload any underwater image to detect marine organisms with model labels, reference photos, and live descriptions.")

conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.45, 0.05)

@st.cache_resource
def load_model(version):
    asset, digest, count = MODELS[version]
    # Both release assets are raw PyTorch checkpoints, despite the .zip suffixes.
    path = Path(asset).with_suffix(".pt")
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        with st.spinner(f"Downloading {version}..."):
            response = requests.get(RELEASE + asset, timeout=120)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError("Unexpected model checksum")
            temp = path.with_suffix(".part")
            temp.write_bytes(response.content)
            temp.replace(path)
    detector = YOLO(str(path))
    if len(detector.names) != count:
        raise ValueError("Unexpected model label count")
    return detector

@st.cache_data(ttl=86400)
def fetch_species_info(scientific_name: str):
    """Fetch a live summary, reference photo URL, and Wikipedia link for any marine class."""
    page_title = WIKI_OVERRIDES.get(scientific_name, scientific_name)
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{page_title}"
    try:
        r = requests.get(url, headers={"User-Agent": "ORCA-Marine-Detector/1.0"}, timeout=5)
        if r.status_code == 200:
            data = r.json()
            extract = data.get("extract", "No description available.")
            page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
            # Prefer fast-loading thumbnail, fallback to original image if needed
            ref_img = (
                data.get("thumbnail", {}).get("source")
                or data.get("originalimage", {}).get("source")
                or ""
            )
            return extract, ref_img, page_url
    except Exception:
        pass
    return "Description temporarily unavailable. Check your internet connection.", "", ""

version = st.sidebar.selectbox("Detection model", [V2, V1])
try:
    model = load_model(version)
except Exception:
    if version == V1:
        raise
    st.warning("ORCA v2 could not load. Using ORCA v1 for this session.")
    version = V1
    model = load_model(version)
st.sidebar.caption(f"Active model: {version}")
uploaded_file = st.file_uploader("Upload an underwater image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_w, img_h = image.size

    with st.spinner("Detecting marine species..."):
        t0 = time.perf_counter()
        res = model.predict(source=image, imgsz=640, conf=conf_thresh, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

    # 1. Scientific-labeled image
    if version == V1:
        sci_pil = Image.fromarray(res.plot()[:, :, ::-1])

    # 2. English-labeled image
    orig_names = dict(res.names)
    if version == V1:
        res.names = {k: ENGLISH_NAMES.get(v, v) for k, v in orig_names.items()}
    eng_pil = Image.fromarray(res.plot()[:, :, ::-1])
    if version == V1:
        res.names = orig_names

    # Only v1 has a separate English translation table
    if version == V1:
        col1, col2, col3 = st.columns(3)
    else:
        col1, col3 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
    if version == V1:
        with col2:
            st.subheader("Scientific Names")
            st.image(sci_pil, use_container_width=True)
    with col3:
        st.subheader(f"{'English Names' if version == V1 else 'Detections'} ({len(res.boxes)} found · {elapsed_ms:.0f} ms)")
        st.image(eng_pil, use_container_width=True)

    if len(res.boxes) > 0:
        # Group detections by unique species and keep the best crop for each
        species_summary = {}
        rows = []
        for b in res.boxes:
            cls_id = int(b.cls[0])
            sci_name = orig_names[cls_id]
            eng_name = ENGLISH_NAMES.get(sci_name, sci_name)
            conf = float(b.conf[0])
            x1, y1, x2, y2 = b.xyxy[0].tolist()

            rows.append({
                **({"English Name": eng_name, "Scientific Name": sci_name} if version == V1 else {"Model Label": sci_name}),
                "Confidence (%)": round(conf * 100, 1),
                "Bounding Box [x1, y1, x2, y2]": str([round(v, 1) for v in (x1, y1, x2, y2)]),
            })

            if sci_name not in species_summary:
                species_summary[sci_name] = {
                    "eng": eng_name,
                    "count": 1,
                    "best_conf": conf,
                    "best_box": (x1, y1, x2, y2),
                }
            else:
                species_summary[sci_name]["count"] += 1
                if conf > species_summary[sci_name]["best_conf"]:
                    species_summary[sci_name]["best_conf"] = conf
                    species_summary[sci_name]["best_box"] = (x1, y1, x2, y2)

        # Dual-Photo Species Cards: Cropped Detection + Bigger Reference Photo + Live Description
        st.divider()
        st.subheader(f"🔎 Identified Marine Species ({len(species_summary)} unique)")

        for sci_name, info in sorted(species_summary.items(), key=lambda x: -x[1]["count"]):
            x1, y1, x2, y2 = info["best_box"]
            pad = 12
            crop = image.crop((
                max(0, int(x1) - pad),
                max(0, int(y1) - pad),
                min(img_w, int(x2) + pad),
                min(img_h, int(y2) + pad),
            ))
            desc, ref_img, wiki_url = fetch_species_info(sci_name)

            c_crop, c_ref, c_txt = st.columns([1, 1.3, 2.5])
            with c_crop:
                st.image(
                    crop,
                    caption=f"Detected Crop ({info['best_conf']*100:.1f}%)",
                    use_container_width=True,
                )
            with c_ref:
                if ref_img:
                    st.image(
                        ref_img,
                        caption=f"Reference: {info['eng']}",
                        use_container_width=True,
                    )
                else:
                    st.info("No reference photo available.")
            with c_txt:
                st.markdown(f"### {info['eng']} *({sci_name})*" if version == V1 else f"### {sci_name}")
                st.markdown(f"**Detected Count:** {info['count']}  |  **Top Confidence:** {info['best_conf']*100:.1f}%")
                st.write(desc)
                if wiki_url:
                    st.markdown(f"[Read more on Wikipedia ↗]({wiki_url})")
            st.divider()

        # Full Bounding Box Table inside a collapsible expander
        with st.expander(f"📋 View All {len(rows)} Bounding Box Detections"):
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Download button for English-annotated image
        buf = io.BytesIO()
        eng_pil.save(buf, format="PNG")
        st.download_button(
            "⬇️ Download English-Labeled Image" if version == V1 else "⬇️ Download Labeled Image",
            buf.getvalue(),
            "orca_detected_english.png",
            "image/png",
        )
    else:
        st.info("No organisms detected at this confidence threshold. Try lowering the slider on the left.")
