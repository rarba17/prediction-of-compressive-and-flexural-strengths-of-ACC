import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow import keras
import joblib

# --- Constants
DATA_FILE = Path("Updated_AAC_Formulations (3).xlsx")
TARGETS = {
    "compressive": "28-d Cubic compressive strength (MPa)",
    "flexural"  : "28-dfst-cylinder (MPa)",
}
TEST_SIZE    = 0.3
RANDOM_STATE = 42
EPOCHS       = 300
BATCH_SIZE   = 32
PATIENCE     = 25

# --- Load data
df = pd.read_excel(DATA_FILE)

# --- Feature engineering with safe ratios
# Identify water and binder columns dynamically
water_cols = [c for c in df.columns if 'water' in c.lower()]
binder_cols = [c for c in df.columns if any(kw in c.lower() for kw in ['cement','flyash','slag'])]

# Compute water-to-binder ratio with zero handling
if water_cols and binder_cols:
    binder_sum = df[binder_cols].sum(axis=1)
    binder_sum.replace(0, np.nan, inplace=True)
    df['w_b_ratio'] = df[water_cols[0]] / binder_sum

# Oxide ratios with zero handling
def safe_div(n, d, name):
    d = d.replace(0, np.nan)
    df[name] = n / d

# CaO/SiO2 and SiO2/Al2O3
tmp = {c.lower(): c for c in df.columns}
if 'cao' in tmp and 'sio2' in tmp:
    safe_div(df[tmp['cao']], df[tmp['sio2']], 'CaO_SiO2_ratio')
if 'sio2' in tmp and 'al2o3' in tmp:
    safe_div(df[tmp['sio2']], df[tmp['al2o3']], 'SiO2_Al2O3_ratio')

# Interaction: cement * w_b_ratio
tmp_cement = [c for c in df.columns if 'cement' in c.lower()]
if tmp_cement and 'w_b_ratio' in df:
    df['cement_wbr_interaction'] = df[tmp_cement[0]] * df['w_b_ratio']

# --- Replace infinite and too large values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# --- Prepare feature list (exclude targets)
numeric_cols = df.select_dtypes(include='number').columns.tolist()
features = [c for c in numeric_cols if c not in TARGETS.values()]
X_raw = df[features].copy()

# --- Preprocessing pipeline (median impute + standard scale)
preprocessor = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale' , StandardScaler()),
])
X_proc = preprocessor.fit_transform(X_raw)
joblib.dump(preprocessor, 'scaler.pkl')   # save for inference

# --- Enhanced ANN model factory
def make_ann(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4)),
        keras.layers.BatchNormalization(),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(1, name='output'),
    ], name='enhanced_ann')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='mse'
    )
    return model

# --- Train and save models for each target
for name, col in TARGETS.items():
    print(f"\nTraining enhanced ANN for '{name}' strength...")
    y = df[col]
    mask = y.notna()
    X, y = X_proc[mask], y[mask].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = make_ann(X_tr.shape[1])
    cb = keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)

    history = model.fit(
        X_tr, y_tr,
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=[cb]
    )

    # Evaluate on test set
    preds = model.predict(X_te).ravel()
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    mae  = mean_absolute_error(y_te, preds)
    print(f"{name.title():>10} | RMSE: {rmse:.2f} MPa | MAE: {mae:.2f} MPa")

    # Save the enhanced model
    model.save(f"ann_{name}_enhanced.h5")

print("\n✅ All enhanced models trained and saved.")
