"""Streamlit UI for Brain Bleed Detection on Head CT Scans (ResNet-50 multi-label)."""

from pathlib import Path
import pickle

import cv2
import numpy as np
import pydicom
import streamlit as st
import torch

from preprocessing import SUBTYPES, apply_three_windows, to_model_tensor, validate_ct_slice
from train_model import BUNDLE_PATH, BrainBleedNet, predict_with_uncertainty

st.set_page_config(
    page_title="Brain Bleed Detection on CT",
    layout="wide",
)


@st.cache_resource
def load_brain_bleed_model():
    """Load ResNet-50 multi-label checkpoint from brain_bleed_bundle.pkl."""
    bundle_path = Path(BUNDLE_PATH)
    img_size = 256
    subtypes = list(SUBTYPES)

    if bundle_path.exists():
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)
        model = BrainBleedNet(pretrained=False)
        state_fp32 = {k: v.float() for k, v in bundle["model_state"].items()}
        model.load_state_dict(state_fp32)
        img_size = int(bundle.get("image_size", img_size))
        subtypes = list(bundle.get("subtypes", subtypes))
    else:
        model = BrainBleedNet(pretrained=True)

    model.eval()
    return model, img_size, subtypes


def _make_demo_hu(size: int = 256) -> np.ndarray:
    """Create a synthetic head CT Hounsfield-unit array preview when no scan is uploaded."""
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - 128) ** 2 + ((yy - 128) * 0.9) ** 2)
    hu = np.full((size, size), -1000.0, dtype=np.float32)
    hu[(dist <= 96) & (dist > 84)] = 820.0
    hu[dist <= 84] = 32.0
    vent = (np.abs(xx - 128) < 16) & (np.abs(yy - 128) < 26) & (np.abs(xx - 128) > 3)
    hu[vent] = 6.0
    return hu


def _decode_ct_upload(uploaded_file, size: int) -> np.ndarray:
    """Convert uploaded .dcm (with HU rescale) or .png/.jpg CT image into 3 contrast windows."""
    raw_bytes = uploaded_file.read()
    name = uploaded_file.name.lower()
    if name.endswith(".dcm"):
        from io import BytesIO

        ds = pydicom.dcmread(BytesIO(raw_bytes))
        hu = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        return apply_three_windows(hu * slope + intercept, size=size)

    arr = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return apply_three_windows(_make_demo_hu(size), size=size)
    hu_approx = gray.astype(np.float32) * (120.0 / 255.0)
    return apply_three_windows(hu_approx, size=size)


model, img_size, subtypes = load_brain_bleed_model()

with st.sidebar:
    st.title("Brain Bleed CT Triage")
    st.write(
        "Evaluates a single head CT slice across three radiology contrast windows "
        "(brain, blood, soft tissue) to estimate overall bleed probability and five subtypes."
    )

st.title("Brain Bleed Detection on Head CT")
st.write(
    "Upload a head CT DICOM (.dcm) or slice image (.png, .jpg) to inspect the three contrast "
    "windows and view subtype screening probabilities."
)

with st.container(border=True):
    col_img, col_out = st.columns([1.2, 1])

    with col_out:
        uploaded = st.file_uploader("Upload Head CT Slice (.dcm, .png, .jpg)", type=["dcm", "png", "jpg", "jpeg"])

    if uploaded is not None:
        stacked_3ch = _decode_ct_upload(uploaded, img_size)
    else:
        stacked_3ch = apply_three_windows(_make_demo_hu(img_size), size=img_size)

    with col_img:
        st.subheader("Three Hounsfield Windows")
        w1, w2, w3 = st.columns(3)
        w1.image(stacked_3ch[:, :, 0], caption="Brain (40 / 80)", clamp=True)
        w2.image(stacked_3ch[:, :, 1], caption="Blood (80 / 200)", clamp=True)
        w3.image(stacked_3ch[:, :, 2], caption="Soft Tissue (40 / 380)", clamp=True)

    with col_out:
        valid_scan, scan_reason = validate_ct_slice(stacked_3ch)
        if not valid_scan:
            st.warning(f"Input blocked from inference: {scan_reason}")
        elif st.button("Predict Brain Bleed Risk", type="primary"):
            x = torch.from_numpy(to_model_tensor(stacked_3ch)).unsqueeze(0).float()
            mean_probs, std_probs = predict_with_uncertainty(model, x, n_mc=6)
            st.session_state["ct_probs"] = {name: float(mean_probs[i]) for i, name in enumerate(subtypes)}
            st.session_state["ct_std"] = {name: float(std_probs[i]) for i, name in enumerate(subtypes)}

        if "ct_probs" in st.session_state:
            res = st.session_state["ct_probs"]
            stds = st.session_state.get("ct_std", {})
            any_prob = res.get("any", 0.0)
            any_std = stds.get("any", 0.0)
            subtype_items = [(k, v) for k, v in res.items() if k != "any"]
            top_name, top_prob = max(subtype_items, key=lambda item: item[1])

            m1, m2 = st.columns(2)
            m1.metric("Any Bleed Risk", f"{any_prob * 100:.1f}%")
            m2.metric("Highest Subtype", f"{top_name.title()}")
            st.write(f"Model stability (MC-Dropout uncertainty): **± {any_std * 100:.1f}%**")

            if any_std >= 0.15:
                st.warning("High predictive uncertainty detected — verify CT slice orientation or contrast.")
            elif any_prob >= 0.5:
                st.warning(f"Elevated bleed signal detected (strongest subtype: {top_name}, {top_prob * 100:.1f}%).")
            else:
                st.info("No acute intracranial hemorrhage pattern detected above screening threshold.")

            st.subheader("Subtype Probabilities")
            for name, p in subtype_items:
                st.progress(min(max(p, 0.0), 1.0), text=f"{name.title()}: {p * 100:.1f}%")
