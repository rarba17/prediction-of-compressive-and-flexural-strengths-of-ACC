import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt

# ── Config ───────────────────────────────────────────────────────────────
DATA_FILE    = Path("Updated_AAC_Formulations (3).xlsx")
SCALER_FILE  = Path("scaler.pkl")
MODEL_C_FILE = Path("ann_compressive_enhanced.h5")

TEST_SIZE    = 0.3    # 70/30 split
RANDOM_STATE = 42

# ── Load artefacts ───────────────────────────────────────────────────────
print("Loading scaler and ANN model…")
preprocessor = joblib.load(SCALER_FILE)
ann = tf.keras.models.load_model(MODEL_C_FILE, compile=False)

# ── Read & feature-engineer data ───────────────────────────────────────────
df = pd.read_excel(DATA_FILE)

# Water-to-binder ratio
tmp_water = [c for c in df.columns if 'water' in c.lower()]
tmp_binder = [c for c in df.columns if any(kw in c.lower() for kw in ['cement','flyash','slag'])]
if tmp_water and tmp_binder:
    binder_sum = df[tmp_binder].sum(axis=1).replace(0, np.nan)
    df['w_b_ratio'] = df[tmp_water[0]] / binder_sum

# Oxide ratios
tmp = {c.lower(): c for c in df.columns}
def safe_div(n, d, name):
    denom = df[d].replace(0, np.nan)
    df[name] = df[n] / denom
if 'cao' in tmp and 'sio2' in tmp:
    safe_div(tmp['cao'], tmp['sio2'], 'CaO_SiO2_ratio')
if 'sio2' in tmp and 'al2o3' in tmp:
    safe_div(tmp['sio2'], tmp['al2o3'], 'SiO2_Al2O3_ratio')

# Interaction term
tmp_cement = [c for c in df.columns if 'cement' in c.lower()]
if tmp_cement and 'w_b_ratio' in df.columns:
    df['cement_wbr_interaction'] = df[tmp_cement[0]] * df['w_b_ratio']

# Replace infs & NaNs from engineering
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Prepare feature matrix (exclude target)
targets = ["28-d Cubic compressive strength (MPa)", "28-dfst-cylinder (MPa)"]
numeric_cols = df.select_dtypes(include='number').columns.tolist()
features = [c for c in numeric_cols if c not in targets]
X_raw = df[features]

# ── Preprocess & split ────────────────────────────────────────────────────
print("Applying preprocessing…")
X_proc = preprocessor.transform(X_raw)
y = df["28-d Cubic compressive strength (MPa)"].values
mask = np.isfinite(y)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_proc[mask], y[mask], test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# ── Baseline models ───────────────────────────────────────────────────────
print("Training baseline models…")
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
}
for m in models.values(): m.fit(X_tr, y_tr)

# ── ANN prediction ────────────────────────────────────────────────────────
print("Predicting with ANN…")
pred_ann = ann.predict(X_te, verbose=0).flatten()

# ── Evaluate & print results ───────────────────────────────────────────────
results = []
preds = [pred_ann] + [models[k].predict(X_te) for k in models]
for name, pred in zip(["ANN"] + list(models.keys()), preds):
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    mae  = mean_absolute_error(y_te, pred)
    r2   = r2_score(y_te, pred)
    results.append({"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2})

res_df = pd.DataFrame(results)
print("\nBenchmark Results:\n", res_df)

# Residual plot for ANN
plt.figure(figsize=(6,4))
plt.scatter(y_te, pred_ann, alpha=0.6)
plt.plot([y_te.min(), y_te.max()],[y_te.min(), y_te.max()],'r--')
plt.xlabel("Actual 28d Compressive (MPa)")
plt.ylabel("Predicted")
plt.title("ANN: Predicted vs Actual")
plt.tight_layout()
plt.show()