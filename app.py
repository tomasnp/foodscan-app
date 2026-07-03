import glob
import os

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

import timm

# ──────────────────────────────────────────────────────────────
#  FOODSCAN — CALORIE ESTIMATOR
#  Loads the trained checkpoints (best_model_fold_*.pt). Each checkpoint is a
#  dict {"model": state_dict, "model_name", "img_size", "target_mode",
#  "target_mean", "target_std", ...} — so the app rebuilds the exact architecture
#  and preprocessing from the file itself. If several folds are present they are
#  ensembled for the best prediction.
# ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="FoodScan — Calorie Estimator", page_icon="🍽️", layout="centered")

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
# Verified against the teammate's train.py (FoodRegressor):
HEAD_ACTIVATION = nn.SiLU                       # head is Linear→BN→SiLU→Dropout→Linear
IMAGENET_MEAN = (0.485, 0.456, 0.406)           # train.py normalizes with ImageNet stats
IMAGENET_STD  = (0.229, 0.224, 0.225)

# ── PAGE HEADER ───────────────────────────────────────────────
st.title("🍽️ FoodScan")
st.subheader("Food Calorie Estimator")
st.write(
    "Upload a photo of a food dish and the model will estimate "
    "its total calorie content."
)
st.divider()


# ── MODEL DEFINITION ─────────────────────────────────────────
# Mirrors the training notebook: a timm feature extractor + an MLP regression head.
class CalorieNet(nn.Module):
    def __init__(self, model_name: str, hidden: int = 256, head_dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        feat = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Linear(feat, hidden),
            nn.BatchNorm1d(hidden),
            HEAD_ACTIVATION(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


@st.cache_resource
def load_models():
    """Load every best_model_fold_*.pt found next to app.py, ready for ensembling."""
    paths = sorted(glob.glob(os.path.join(MODEL_DIR, "best_model_fold_*.pt")))
    if not paths:
        raise FileNotFoundError(
            "No checkpoint found. Put best_model_fold_*.pt next to app.py."
        )
    models, meta = [], None
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        state = ck["model"]
        hidden = state["head.0.weight"].shape[0]
        m = CalorieNet(ck["model_name"], hidden=hidden,
                       head_dropout=ck.get("head_dropout", 0.3))
        m.load_state_dict(state, strict=True)
        m.eval()
        models.append(m)
        meta = ck  # metadata is identical across folds
    return models, meta


# ── PREPROCESSING ─────────────────────────────────────────────
# Identical to train.py's build_eval_tf: Resize(size, size) + ImageNet normalize.
def get_transform(meta):
    size = meta["img_size"]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ── INFERENCE ────────────────────────────────────────────────
def predict(image: Image.Image, models, meta) -> float:
    tensor = get_transform(meta)(image).unsqueeze(0)
    # 4-way flip TTA (identity, hflip, vflip, hvflip) — matches train.py inference.
    views = [tensor, torch.flip(tensor, [3]), torch.flip(tensor, [2]), torch.flip(tensor, [2, 3])]
    preds = []
    with torch.no_grad():
        for m in models:
            for v in views:
                z = m(v).item()
                if meta["target_mode"] == "log":
                    cal = torch.expm1(torch.tensor(z * meta["target_std"] + meta["target_mean"])).item()
                else:  # plain standardization
                    cal = z * meta["target_std"] + meta["target_mean"]
                preds.append(cal)
    return round(max(0.0, sum(preds) / len(preds)), 1)


# ── MAIN UI ──────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear photo of a single food dish",
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded image", use_container_width=True)
    with col2:
        st.write("")
        st.write("")
        with st.spinner("Estimating calories..."):
            try:
                models, meta = load_models()
                prediction = predict(image, models, meta)
                st.metric(label="Estimated Calories", value=f"{prediction:.0f} kcal")
                st.caption(f"{len(models)}-fold ensemble · {meta['model_name'].split('.')[0]}")
            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:  # noqa: BLE001
                st.error(f"Prediction failed: {e}")

st.divider()
st.caption(
    "FoodScan Challenge — Deep Learning For Images | "
    "M2 IASD Apprenticeship | Université Paris Dauphine - PSL"
)
