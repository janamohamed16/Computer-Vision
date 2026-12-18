"""Interactive ISP web demo.  Run:  streamlit run app.py

Upload a RAW-like file (.npy Bayer + optional .json metadata, or a DNG with
rawpy installed) or use a bundled sample, then step through the ISP stages
with the slider. Optionally upload the phone's JPEG of the same shot for a
side-by-side comparison (stretch goal).
"""
from __future__ import annotations

import io
import json
import tempfile

import cv2
import numpy as np
import streamlit as st

import isp
from make_samples import SAMPLES_DIR, ensure_samples

st.set_page_config(page_title="Build-Your-Own ISP", layout="wide")
st.title("Build-Your-Own ISP")
st.caption("RAW sensor data to a viewable photo: black level, demosaic, white balance, colour correction, gamma.")

ensure_samples()
samples = sorted(SAMPLES_DIR.glob("*.npy"))

with st.sidebar:
    st.header("Input")
    src = st.radio("RAW source", ["bundled sample", "upload"])
    raw = meta = None
    if src == "bundled sample":
        choice = st.selectbox("sample", [p.stem for p in samples])
        raw, meta = isp.load_raw(SAMPLES_DIR / f"{choice}.npy")
    else:
        up = st.file_uploader("RAW (.npy or .dng)", type=["npy", "dng"])
        up_meta = st.file_uploader("metadata (.json, optional)", type=["json"])
        if up is not None:
            if up.name.endswith(".npy"):
                raw = np.load(io.BytesIO(up.read()))
                meta = isp.RawMeta(**json.load(up_meta)) if up_meta else isp.RawMeta()
                meta.wb_gains = tuple(meta.wb_gains)
            else:
                with tempfile.NamedTemporaryFile(suffix=".dng", delete=False) as f:
                    f.write(up.read())
                raw, meta = isp.load_raw(f.name)
    st.header("Pipeline")
    dm = st.selectbox("demosaic", ["bilinear", "ea", "vng"])
    wb = st.selectbox("white balance", ["camera", "gray_world", "white_patch", "none"])
    ccm = st.checkbox("colour correction matrix", value=True)
    exposure = st.slider("exposure", 0.25, 4.0, 1.0, 0.05)
    ref_up = st.file_uploader("phone JPEG of the same shot (optional)", type=["jpg", "jpeg", "png"])

if raw is None:
    st.info("Upload a RAW file or pick a bundled sample.")
    st.stop()

stages = isp.run(raw, meta, isp.ISPConfig(dm, wb, ccm, exposure))
names = list(stages)
k = st.select_slider("ISP stage", options=list(range(len(names))), value=len(names) - 1,
                     format_func=lambda i: names[i])
col1, col2 = st.columns(2)
col1.image(stages[names[k]], caption=names[k], width="stretch")
if ref_up is not None:
    ref = cv2.imdecode(np.frombuffer(ref_up.read(), np.uint8), cv2.IMREAD_COLOR)
    col2.image(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB), caption="phone JPEG", width="stretch")
else:
    col2.image(stages[names[-1]], caption="final output", width="stretch")

with st.expander("RAW metadata"):
    st.json({"shape": list(raw.shape), "dtype": str(raw.dtype), **isp.asdict(meta)})
