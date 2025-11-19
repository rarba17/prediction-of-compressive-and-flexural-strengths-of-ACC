import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path

# ─── Config ────────────────────────────────────────────────────────────────
DATA_FILE     = Path("Updated_AAC_Formulations (3).xlsx")
SCALER_FILE   = Path("scaler.pkl")
MODEL_C_FILE  = Path("ann_compressive_enhanced.h5")  # adjust names if needed
MODEL_F_FILE  = Path("ann_flexural_enhanced.h5")
OUTPUT_FILE   = Path("concrete_strength_predictions.xlsx")

# ─── Load artefacts ───────────────────────────────────────────────────────
print("Loading scaler and models…")
scaler  = joblib.load(SCALER_FILE)
model_c = tf.keras.models.load_model(MODEL_C_FILE, compile=False)
model_f = tf.keras.models.load_model(MODEL_F_FILE, compile=False)

# ─── Read data ─────────────────────────────────────────────────────────────
df = pd.read_excel(DATA_FILE)

# ─── Feature engineering (same as training) ─────────────────────────────────
# Identify water column
water_cols = [c for c in df.columns if 'water' in c.lower()]
# Identify binder columns
binder_cols = [c for c in df.columns if any(kw in c.lower() for kw in ['cement','flyash','slag'])]

if water_cols and binder_cols:
    binder_sum = df[binder_cols].sum(axis=1).replace(0, np.nan)
    df['w_b_ratio'] = df[water_cols[0]] / binder_sum

# Oxide ratios
tmp = {c.lower(): c for c in df.columns}
def safe_div(n_col, d_col, name):
    d = df[d_col].replace(0, np.nan)
    df[name] = df[n_col] / d

if 'cao' in tmp and 'sio2' in tmp:
    safe_div(tmp['cao'], tmp['sio2'], 'CaO_SiO2_ratio')
if 'sio2' in tmp and 'al2o3' in tmp:
    safe_div(tmp['sio2'], tmp['al2o3'], 'SiO2_Al2O3_ratio')

# Interaction
tmp_cement = [c for c in df.columns if 'cement' in c.lower()]
if tmp_cement and 'w_b_ratio' in df:
    df['cement_wbr_interaction'] = df[tmp_cement[0]] * df['w_b_ratio']

# Replace infs
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# ─── Prepare features ───────────────────────────────────────────────────────
numeric_cols = df.select_dtypes(include='number').columns.tolist()
# Exclude targets
TARGETS = ["28-d Cubic compressive strength (MPa)", "28-dfst-cylinder (MPa)"]
features = [c for c in numeric_cols if c not in TARGETS]
X_raw = df[features]

# ─── Preprocess & predict ──────────────────────────────────────────────────
print("Applying preprocessing…")
X_scaled = scaler.transform(X_raw)

print("Predicting compressive strength…")
pred_c = model_c.predict(X_scaled, verbose=0).flatten()

print("Predicting flexural strength…")
pred_f = model_f.predict(X_scaled, verbose=0).flatten()

# ─── Attach & save ─────────────────────────────────────────────────────────
df['Pred_Compressive_28d_MPa'] = pred_c
df['Pred_Flexural_28d_MPa'] = pred_f

print(f"Saving predictions to {OUTPUT_FILE}…")
df.to_excel(OUTPUT_FILE, index=False)

print("✅ Done!")
