import os
import numpy as np
import json
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import joblib

DATA_DIR = "dataset"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

faces_path = os.path.join(DATA_DIR, "faces.npy")
labels_path = os.path.join(DATA_DIR, "labels.npy")
label_map_path = os.path.join(DATA_DIR, "label_map.json")

# ---------------------------------------------
# LOAD DATA
# ---------------------------------------------
print("\n📌 Loading extracted face data...")

if not os.path.exists(faces_path):
    print("❌ faces.npy not found")
    exit()

faces = np.load(faces_path)
labels = np.load(labels_path)

with open(label_map_path, "r") as f:
    label_map = json.load(f)

print(f"✔ Loaded {faces.shape[0]} face samples.")
print(f"✔ Loaded label map: {label_map}")

# ---------------------------------------------
# RESHAPE FACES FOR PCA
# ---------------------------------------------
num_samples, h, w = faces.shape
faces_flat = faces.reshape(num_samples, h * w)

print(f"📏 Flattened faces to: {faces_flat.shape}")

# ---------------------------------------------
# SAFE PCA COMPONENT SELECTION
# ---------------------------------------------
max_components = min(num_samples, h * w)

# Set components to 95% of max samples (safer)
n_components = max(10, min(50, max_components - 2))

print(f"\n🔄 Applying PCA with n_components={n_components} (auto-adjusted) ...")

pca = PCA(n_components=n_components, whiten=True)
faces_pca = pca.fit_transform(faces_flat)

print("✔ PCA transformation complete.")
print(f"📉 New PCA shape: {faces_pca.shape}")

# ---------------------------------------------
# TRAIN CLASSIFIER
# ---------------------------------------------
print("\n🤖 Training SVM classifier...")

svm = SVC(kernel="linear", probability=True)
svm.fit(faces_pca, labels)

print("✔ Model trained successfully!")

# ---------------------------------------------
# SAVE MODELS
# ---------------------------------------------
joblib.dump(pca, os.path.join(MODEL_DIR, "pca_model.pkl"))
joblib.dump(svm, os.path.join(MODEL_DIR, "svm_model.pkl"))

with open(os.path.join(MODEL_DIR, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=4)

print("\n💾 Models saved:")
print("   - models/pca_model.pkl")
print("   - models/svm_model.pkl")
print("   - models/label_map.json")

print("\n🎉 Training complete!")
