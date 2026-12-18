"""Leaf diagnosis web demo (Gradio) - ready for a free Hugging Face Space.

    python app.py --model runs/cnn/model.pt
On Hugging Face Spaces: copy app.py, the cvcommon/ folder, requirements and
model.pt into the Space; set MODEL_PATH if the checkpoint lives elsewhere.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from cvcommon import dl

ADVICE = {
    "healthy": "No disease signs detected.",
    "early_blight": "Remove infected lower leaves; consider a copper or chlorothalonil fungicide.",
    "late_blight": "Act fast: remove and destroy infected plants; avoid overhead watering.",
    "leaf_mold": "Improve ventilation and lower humidity; remove affected leaves.",
    "powdery_mildew": "Improve air flow; sulfur or potassium bicarbonate sprays help.",
}


def build(model_path: str):
    import gradio as gr
    model, meta = dl.load_checkpoint(model_path)

    def diagnose(img_rgb: np.ndarray):
        if img_rgb is None:
            return {}, ""
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        probs = dl.predict_image(model, meta, bgr)
        top = max(probs, key=probs.get)
        x = dl.bgr_to_tensor(bgr, meta["img_size"])
        cam = dl.grad_cam(model, x, meta["class_names"].index(top))
        heat = dl.overlay_heatmap(cv2.resize(bgr, (meta["img_size"],) * 2), cam)
        tip = ADVICE.get(top, "")
        return probs, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), f"**{top}** ({100 * probs[top]:.0f}%). {tip}"

    return gr.Interface(
        fn=diagnose, inputs=gr.Image(label="Leaf photo"),
        outputs=[gr.Label(num_top_classes=3, label="Diagnosis"), gr.Image(label="Where the model looked (Grad-CAM)"),
                 gr.Markdown()],
        title="Crop leaf disease classifier",
        description="Upload a photo of a single leaf on a plain background. Educational demo, not agronomic advice.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", "runs/cnn/model.pt"))
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.model).launch(share=a.share)
