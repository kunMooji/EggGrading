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
img_path_left = input("🖼 Masukkan path gambar telur sisi KIRI: ").strip()
img_path_right = input("🖼 Masukkan path gambar telur sisi KANAN: ").strip()
berat_input = float(input("⚖ Masukkan berat telur (gram): "))

if not os.path.exists(img_path_left):
    raise FileNotFoundError(f"Gambar sisi kiri tidak ditemukan: {img_path_left}")
if not os.path.exists(img_path_right):
    raise FileNotFoundError(f"Gambar sisi kanan tidak ditemukan: {img_path_right}")

# ==========================
# 3️⃣ Preprocessing Gambar
# ==========================
IMG_SIZE = (224, 224)

# Preprocessing gambar sisi kiri
img_left = image.load_img(img_path_left, target_size=IMG_SIZE)
img_array_left = image.img_to_array(img_left)
img_array_left = np.expand_dims(img_array_left, axis=0)
img_array_left = tf.keras.applications.efficientnet.preprocess_input(img_array_left)

# Preprocessing gambar sisi kanan
img_right = image.load_img(img_path_right, target_size=IMG_SIZE)
img_array_right = image.img_to_array(img_right)
img_array_right = np.expand_dims(img_array_right, axis=0)
img_array_right = tf.keras.applications.efficientnet.preprocess_input(img_array_right)

# ==========================
# 4️⃣ Normalisasi Berat (Z-score)
# ==========================
normalized_weight = (berat_input - weight_mean) / weight_std
weight_array = np.array([[normalized_weight]], dtype=np.float32)

# ==========================
# 5️⃣ Prediksi dari Kedua Sisi
# ==========================
pred_left = model.predict([img_array_left, weight_array])
pred_left = pred_left[0]

pred_right = model.predict([img_array_right, weight_array])
pred_right = pred_right[0]

# Rata-rata prediksi dari kedua sisi
pred_combined = (pred_left + pred_right) / 2

# ==========================
# 6️⃣ Output Akhir
# ==========================
class_labels = ["Grade A", "Grade B", "Grade C"]

# Hasil untuk sisi kiri
pred_class_left = np.argmax(pred_left)
confidence_left = np.max(pred_left)

# Hasil untuk sisi kanan
pred_class_right = np.argmax(pred_right)
confidence_right = np.max(pred_right)

# Hasil gabungan
pred_class_combined = np.argmax(pred_combined)
confidence_combined = np.max(pred_combined)

print("\n======================")
print("📌 HASIL SISI KIRI:")
print(f"   Prediksi   : {class_labels[pred_class_left]}")
print(f"   Confidence : {confidence_left:.4f}")
print("\n📌 HASIL SISI KANAN:")
print(f"   Prediksi   : {class_labels[pred_class_right]}")
print(f"   Confidence : {confidence_right:.4f}")
print("\n📌 HASIL GABUNGAN:")
print(f"   Prediksi   : {class_labels[pred_class_combined]}")
print(f"   Confidence : {confidence_combined:.4f}")
print(f"   Berat Input: {berat_input:.1f} g (normalized={normalized_weight:.4f})")
print("======================")