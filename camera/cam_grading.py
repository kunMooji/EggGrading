import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
from datetime import datetime
from keras.models import load_model
import tensorflow as tf

# ========================================
# KONFIGURASI PATH
# ========================================
SAVE_DIR = r"C:\Users\hilmi\CITRA TELUR\Captured"
MODEL_PATH = r"C:\Users\hilmi\CITRA TELUR\Berat1.0\efficientnet_telur_with_weight.keras"
NORMALIZATION_PATH = r"C:\Users\hilmi\CITRA TELUR\Berat1.0\weight_normalization.npz"

os.makedirs(SAVE_DIR, exist_ok=True)

# ========================================
# LOAD MODEL DAN NORMALISASI
# ========================================
print("🔹 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

if os.path.exists(NORMALIZATION_PATH):
    weight_norm = np.load(NORMALIZATION_PATH)
    weight_mean = float(weight_norm["mean"])
    weight_std = float(weight_norm["std"])
    print(f"📏 Normalization loaded: mean={weight_mean:.4f}, std={weight_std:.4f}")
else:
    print("⚠ Normalization file not found! Using default mean=50, std=10")
    weight_mean, weight_std = 50.0, 10.0

# ========================================
# FUNGSI SEGMENTASI TELUR
# ========================================
def segmentasi_telur(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    mask_val = (v < 230) & (v > 40)
    mask_val = mask_val.astype(np.uint8) * 255

    lower = np.array([5, 40, 40])
    upper = np.array([35, 255, 255])
    mask_color = cv2.inRange(hsv, lower, upper)

    mask = cv2.bitwise_and(mask_color, mask_val)

    kernel = np.ones((7,7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Ambil blob terbesar
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask2 = np.zeros_like(mask)
        mask2[labels == largest_label] = 255
        mask = mask2

    # Erosi untuk memotong tepi
    kernel_erode = np.ones((3,3), np.uint8)  
    mask = cv2.erode(mask, kernel_erode, iterations=2)
    
    segmented = cv2.bitwise_and(img, img, mask=mask)

    return segmented, mask

# ========================================
# FUNGSI PREDIKSI GRADE
# ========================================
def predict_grade(img, berat_gram):
    IMG_SIZE = (224, 224)
    
    # Resize dan preprocess gambar
    img_resized = cv2.resize(img, IMG_SIZE)
    img_array = np.expand_dims(img_resized, axis=0)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    
    # Normalisasi berat
    normalized_weight = (berat_gram - weight_mean) / weight_std
    weight_array = np.array([[normalized_weight]], dtype=np.float32)
    
    # Prediksi
    prediction = model.predict([img_array, weight_array], verbose=0)
    pred_class = np.argmax(prediction[0])
    confidence = np.max(prediction[0])
    
    class_labels = ["Grade A", "Grade B", "Grade C"]
    
    return class_labels[pred_class], confidence, prediction[0]

# ========================================
# MAIN PROGRAM
# ========================================
def main():
    # Coba buka kamera dengan DirectShow backend (lebih stabil di Windows)
    print("🔹 Membuka kamera index 1...")
    cap0 = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    
    if not cap0.isOpened():
        print("⚠ Gagal dengan DirectShow, mencoba MSMF...")
        cap0 = cv2.VideoCapture(1)
    
    if not cap0.isOpened():
        print("❌ ERROR: Tidak dapat membuka kamera index 0")
        return
    
    # Set properti kamera untuk stabilitas
    cap0.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap0.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap0.set(cv2.CAP_PROP_FPS, 30)
    
    print("✅ Kamera 0 berhasil dibuka")
    
    print("🔹 Membuka kamera index 2...")
    cap2 = cv2.VideoCapture(2, cv2.CAP_DSHOW)
    
    if not cap2.isOpened():
        print("⚠ Gagal dengan DirectShow, mencoba MSMF...")
        cap2 = cv2.VideoCapture(2)
    
    if not cap2.isOpened():
        print("❌ ERROR: Tidak dapat membuka kamera index 2")
        cap0.release()
        return
    
    # Set properti kamera untuk stabilitas
    cap2.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap2.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap2.set(cv2.CAP_PROP_FPS, 30)
    
    print("✅ Kamera 2 berhasil dibuka")
    
    print("="*60)
    print("SISTEM DETEKSI GRADE TELUR DUAL CAMERA")
    print("="*60)
    print("Kamera 0: Sisi KIRI")
    print("Kamera 2: Sisi KANAN")
    print("="*60)
    print("Kontrol:")
    print("  W       - Input Berat Telur")
    print("  S       - Capture KEDUA sisi & Deteksi Grade")
    print("  T       - Toggle tampilan segmentasi")
    print("  R       - Reset berat")
    print("  Q / ESC - Keluar")
    print("="*60)
    
    show_segmented = False
    capture_count = 0
    current_weight = None
    
    while True:
        ret0, frame0 = cap0.read()
        ret2, frame2 = cap2.read()
        
        if not ret0:
            print("⚠ WARNING: Gagal membaca frame dari kamera 0, mencoba lagi...")
            cap0.release()
            cap0 = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            continue
            
        if not ret2:
            print("⚠ WARNING: Gagal membaca frame dari kamera 2, mencoba lagi...")
            cap2.release()
            cap2 = cv2.VideoCapture(2, cv2.CAP_DSHOW)
            continue
        
        # Tampilkan frame kamera 0 (KIRI)
        if show_segmented:
            segmented0, mask0 = segmentasi_telur(frame0)
            display0 = segmented0.copy()
        else:
            display0 = frame0.copy()
        
        # Tampilkan frame kamera 2 (KANAN)
        if show_segmented:
            segmented2, mask2 = segmentasi_telur(frame2)
            display2 = segmented2.copy()
        else:
            display2 = frame2.copy()
        
        # Tambahkan info di layar kamera KIRI
        mode_text = "SEGMENTED" if show_segmented else "ORIGINAL"
        cv2.putText(display0, f"KIRI - {mode_text}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if current_weight is None:
            cv2.putText(display0, "Tekan W: Input Berat", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(display0, f"Berat: {current_weight:.1f}g", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(display0, "Tekan S: Capture & Deteksi", (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.putText(display0, f"Total: {capture_count}", (10, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Tambahkan info di layar kamera KANAN
        cv2.putText(display2, f"KANAN - {mode_text}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if current_weight is None:
            cv2.putText(display2, "Tekan W: Input Berat", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(display2, f"Berat: {current_weight:.1f}g", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(display2, "Tekan S: Capture & Deteksi", (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.putText(display2, "T:Toggle | R:Reset | Q:Keluar", (10, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Tampilkan kedua window
        cv2.imshow('Kamera KIRI (Index 0)', display0)
        cv2.imshow('Kamera KANAN (Index 2)', display2)
        
        key = cv2.waitKey(1) & 0xFF
        
        # W - Input Berat Telur
        if key == ord('w') or key == ord('W'):
            print("\n" + "="*60)
            try:
                current_weight = float(input("⚖ Masukkan berat telur (gram): "))
                print(f"✅ Berat telur diset: {current_weight}g")
                print("📸 Tekan S untuk capture kedua sisi sekaligus!")
                print("="*60)
            except ValueError:
                print("❌ Input berat tidak valid!")
                current_weight = None
        
        # S - Capture KEDUA sisi & Deteksi Grade
        elif key == ord('s') or key == ord('S'):
            if current_weight is None:
                print("❌ Input berat terlebih dahulu (tekan W)!")
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # Segmentasi kedua sisi
                left_frame = frame0.copy()
                right_frame = frame2.copy()
                
                left_segmented, left_mask = segmentasi_telur(left_frame)
                right_segmented, right_mask = segmentasi_telur(right_frame)
                
                # Prediksi dari kedua sisi
                print("\n" + "="*60)
                print("🔍 Melakukan prediksi dari kedua kamera...")
                
                grade_left, conf_left, prob_left = predict_grade(left_segmented, current_weight)
                grade_right, conf_right, prob_right = predict_grade(right_segmented, current_weight)
                
                # Rata-rata probabilitas
                prob_combined = (prob_left + prob_right) / 2
                grade_combined = ["Grade A", "Grade B", "Grade C"][np.argmax(prob_combined)]
                conf_combined = np.max(prob_combined)
                
                # Simpan hasil
                # Sisi KIRI (Kamera 0)
                cv2.imwrite(os.path.join(SAVE_DIR, f"left_original_{timestamp}.jpg"), left_frame)
                cv2.imwrite(os.path.join(SAVE_DIR, f"left_segmented_{timestamp}.jpg"), left_segmented)
                
                # Sisi KANAN (Kamera 2)
                cv2.imwrite(os.path.join(SAVE_DIR, f"right_original_{timestamp}.jpg"), right_frame)
                cv2.imwrite(os.path.join(SAVE_DIR, f"right_segmented_{timestamp}.jpg"), right_segmented)
                
                # Tampilkan hasil
                print("\n📌 HASIL PREDIKSI:")
                print(f"   Kamera KIRI (0)  : {grade_left} (confidence: {conf_left:.2%})")
                print(f"   Kamera KANAN (2) : {grade_right} (confidence: {conf_right:.2%})")
                print(f"\n🎯 HASIL AKHIR      : {grade_combined} (confidence: {conf_combined:.2%})")
                print(f"   Berat            : {current_weight:.1f} gram")
                print(f"   Waktu            : {timestamp}")
                print(f"   Disimpan di      : {SAVE_DIR}")
                print("="*60)
                
                capture_count += 1
                
                # Reset berat untuk telur berikutnya
                current_weight = None
                
                print("\n✅ Siap untuk deteksi telur berikutnya!")
                print("   Tekan W untuk input berat telur baru\n")
        
        # T - Toggle tampilan segmentasi
        elif key == ord('t') or key == ord('T'):
            show_segmented = not show_segmented
            mode = "SEGMENTED" if show_segmented else "ORIGINAL"
            print(f"Mode: {mode}")
        
        # R - Reset berat
        elif key == ord('r') or key == ord('R'):
            current_weight = None
            print("\n🔄 Berat direset. Tekan W untuk input berat baru.")
        
        # Q atau ESC - Keluar
        elif key == ord('q') or key == ord('Q') or key == 27:
            print("\n🛑 Menghentikan kedua kamera...")
            break
    
    cap0.release()
    cap2.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print(f"📊 Total deteksi: {capture_count}")
    print(f"📁 Hasil disimpan di: {SAVE_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()