# FoodScan — Streamlit App

Hosted demo that estimates the calories of a dish from a photo, using the trained
`best_model_fold_*.pt` checkpoints.

## How it works

Each checkpoint is a dict `{"model": state_dict, "model_name", "img_size", "target_mode",
"target_mean", "target_std", ...}`. `app.py` reads that metadata and **rebuilds the exact
architecture and preprocessing from the file itself** — no separate config to maintain:

Verified against the teammate's `train.py` (`FoodRegressor`):

- **Backbone:** `tf_efficientnetv2_s.in21k_ft_in1k` (timm), used as a feature extractor.
- **Head:** `Linear(1280→256) → BatchNorm1d → SiLU → Dropout(0.3) → Linear(256→1)`.
- **Target:** standardized `log1p(calories)` → inverted with `expm1(z·std + mean)`.
- **Preprocessing:** resize to 384², normalize with **ImageNet** mean/std
  (0.485/0.456/0.406, 0.229/0.224/0.225), + 4-way flip TTA — identical to `train.py`.

If several `best_model_fold_*.pt` are present, the app **ensembles** them automatically.

## Files

```
streamlit_app/
├── app.py
├── requirements.txt
└── best_model_fold_2.pt      ← the best fold (val MAE ≈ 59). 79 MB < 100 MB → GitHub-OK.
```

Deploying **one fold** (fold 2) keeps the app fast and light for the free tier. To ensemble,
copy more `best_model_fold_*.pt` files into this folder (each < 100 MB, but 5×79 MB ≈ 395 MB
makes the repo heavy and may strain the free-tier memory — one fold is the safe choice).

The architecture, activation (SiLU), normalization (ImageNet) and eval transform were all
confirmed against the teammate's `train.py` — `app.py` loads the checkpoints with
`strict=True` (perfect key match) and reproduces training exactly.

## Run locally

```bash
cd streamlit_app
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 and upload a food image.

## Deploy on Streamlit Community Cloud

1. Push `streamlit_app/` (with `best_model_fold_2.pt`) to a **public** GitHub repo.
2. https://share.streamlit.io → **New app** → pick the repo/branch and `app.py` → Deploy.
   The first build installs Torch/timm (a few minutes); then it's cached.

Inference runs on CPU (~1–2 s/image); memory stays well under the free-tier limit with one fold.
