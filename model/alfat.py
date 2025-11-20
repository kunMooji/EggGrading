import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
from keras.models import load_model
from keras.preprocessing import image
import tensorflow as tf

# ==========================
# 1️⃣ Load Model dan Normalisasi
# ==========================
MODEL_PATH = r"C:\Users\hilmi\CITRA TELUR\Berat1.0\efficientnet_telur_with_weight.keras"
NORMALIZATION_PATH = r"C:\Users\hilmi\CITRA TELUR\Berat1.0\weight_normalization.npz"

print("🔹 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Load normalisasi berat
if os.path.exists(NORMALIZATION_PATH):
    weight_norm = np.load(NORMALIZATION_PATH)
    weight_mean = float(weight_norm["mean"])
    weight_std = float(weight_norm["std"])
    print(f"📏 Normalization loaded: mean={weight_mean:.4f}, std={weight_std:.4f}")
else:
    print("⚠ Normalization file not found! Using default mean=50, std=10")
    weight_mean, weight_std = 50.0, 10.0

# ==========================
# 2️⃣ Input Gambar & Berat
# ==========================
img_path = input("🖼 Masukkan path gambar telur: ").strip()
berat_input = float(input("⚖ Masukkan berat telur (gram): "))

if not os.path.exists(img_path):
    raise FileNotFoundError(f"Gambar tidak ditemukan: {img_path}")

# ==========================
# 3️⃣ Preprocessing Gambar
# ==========================
IMG_SIZE = (224, 224)
img = image.load_img(img_path, target_size=IMG_SIZE)
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

# ==========================
# 4️⃣ Normalisasi Berat (Z-score)
# ==========================
normalized_weight = (berat_input - weight_mean) / weight_std
weight_array = np.array([[normalized_weight]], dtype=np.float32)

# ==========================
# 5️⃣ Prediksi Langsung dari Model
# ==========================
pred = model.predict([img_array, weight_array])
pred = pred[0]

# ==========================
# 6️⃣ Output Akhir
# ==========================
class_labels = ["Grade A", "Grade B", "Grade C"]
pred_class = np.argmax(pred)
confidence = np.max(pred)

print("\n======================")
print(f"🧩 Hasil Prediksi : {class_labels[pred_class]}")
print(f"📊 Confidence     : {confidence:.4f}")
print(f"⚖ Berat Input    : {berat_input:.1f} g (normalized={normalized_weight:.4f})")
print("======================")