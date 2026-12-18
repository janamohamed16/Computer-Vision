"""Leaf diagnosis web demo (Gradio) - ready for a free Hugging Face Space.

    python app.py                       # uses outputs/model.pt (the trained ResNet-18)
On Hugging Face Spaces: copy app.py, the cvcommon/ folder, requirements and
model.pt into the Space; set MODEL_PATH if the checkpoint lives elsewhere.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon import dl

ADVICE = {   # general extension-service guidance, not a prescription
    "healthy": "No disease signs detected.",
    "Bacterial_spot": "Bacterial: avoid overhead watering and working wet plants; copper sprays slow spread; use clean seed.",
    "Early_blight": "Fungal (Alternaria): remove infected lower leaves, mulch, rotate crops; chlorothalonil or copper fungicides.",
    "Late_blight": "Act fast (Phytophthora): remove and destroy infected plants; protectant fungicide on the rest.",
    "Leaf_Mold": "Fungal, humidity-driven (greenhouses): ventilate, lower humidity, remove affected leaves.",
    "Septoria_leaf_spot": "Fungal: remove spotted lower leaves, avoid splashing water, rotate crops.",
    "Spider_mites Two-spotted_spider_mite": "Pest, not a disease: spray undersides with water or insecticidal soap; avoid broad-spectrum insecticides.",
    "Target_Spot": "Fungal (Corynespora): improve air flow, remove debris, fungicide if severe.",
    "Tomato_Yellow_Leaf_Curl_Virus": "Virus spread by whiteflies: control whiteflies, remove infected plants, use resistant varieties.",
    "Tomato_mosaic_virus": "Virus spread by contact: remove infected plants, disinfect tools and hands; no chemical cure.",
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
        description="Tomato leaf disease classifier (ResNet-18 trained on PlantVillage). Works best on one leaf on a plain "
                    "background; accuracy on cluttered field photos is much lower (see the README). "
                    "Educational demo, not agronomic advice.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", str(Path(__file__).parent / "outputs" / "model.pt")))
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.model).launch(share=a.share)
