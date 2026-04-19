import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# ── 1. Load Data ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE_DIR, "crop_recommendation.csv"))
print(f"Dataset shape: {df.shape}")
print(f"Crops: {df['label'].unique().tolist()}")

# ── 2. Features & Target ──────────────────────────────────────────────────────
X = df.drop("label", axis=1)
y = df["label"]

# ── 3. Encode Labels ──────────────────────────────────────────────────────────
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"\nLabel classes: {le.classes_.tolist()}")

# ── 4. Train/Test Split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ── 5. Scale ──────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 6. Train Random Forest ────────────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=4,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_sc, y_train)

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_sc)
acc = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
print("=" * 50)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── 8. Save Artifacts ─────────────────────────────────────────────────────────
joblib.dump(model,  os.path.join(BASE_DIR, "model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "scaler.pkl"))
joblib.dump(le,     os.path.join(BASE_DIR, "label_encoder.pkl"))
print("\n✅ model.pkl, scaler.pkl, label_encoder.pkl saved.")