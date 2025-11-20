import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'

import cv2
import numpy as np
import tensorflow as tf
from keras.applications.efficientnet import preprocess_input
import requests
import sys

from database import SessionLocal
from models import Telur


MODEL_PATH = r"C:\Users\hilmi\CITRA TELUR\efficientnet_telur_single_phase_new.keras"
API_URL = "http://localhost:8000/upload_telur/"


def Removebg(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    mask_val = (v < 230) & (v > 40)
    mask_val = mask_val.astype(np.uint8) * 255
    
    lower = np.array([5, 20, 20])
    upper = np.array([35, 255, 255])
    mask_color = cv2.inRange(hsv, lower, upper)
    
    mask = cv2.bitwise_and(mask_color, mask_val) 
    
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    segmented = cv2.bitwise_and(img, img, mask=mask)
    
    return segmented, mask


def Cropping(img_path):
    img = cv2.imread(img_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)
    padding = int(0.20 * max(w, h))

    x1 = max(x - padding, 0)
    y1 = max(y - padding, 0)
    x2 = min(x + w + padding, img.shape[1])
    y2 = min(y + h + padding, img.shape[0])

    cropped = img[y1:y2, x1:x2]

    new_h, new_w = cropped.shape[:2]
    size = max(new_w, new_h)

    square = np.ones((size, size, 3), dtype=np.uint8) * 255
    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2
    square[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = cropped

    final_img = cv2.resize(square, (224, 224))

    return final_img 


def PredictEgg(model, img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype("float32")

    img_preprocessed = preprocess_input(img_float)
    img_input = np.expand_dims(img_preprocessed, axis=0)

    preds = model.predict(img_input, verbose=0)
    class_id = np.argmax(preds)
    confidence = preds[0][class_id] * 100

    classes = ["Grade A", "Grade B", "Grade C"]
    label = classes[class_id]

    return label, confidence, preds


def adjust_confidence_by_weight(preds, label, berat):
    preds = preds.copy()
    
    classes = ["Grade A", "Grade B", "Grade C"]
    current_class_id = classes.index(label)

    if label == "Grade A" and berat < 55:
        preds[0] -= 0.5
        preds[1] += 0.5
        print(f"[ADJUST] Grade A tapi berat {berat}g < 55g -> turun ke Grade B")

    elif label == "Grade B" and berat >= 65:
        preds[0] += 0.5
        preds[1] -= 0.5
        print(f"[ADJUST] Grade B tapi berat {berat}g >= 65g -> naik ke Grade A")

    preds = np.clip(preds, 0, 1)
    
    preds = preds / preds.sum()
    
    return preds


def process_both_sides(model, img_path_kanan, img_path_kiri, berat):
    cropped_kanan = Cropping(img_path_kanan)
    segmented_kanan, _ = Removebg(cropped_kanan)
    
    cropped_kiri = Cropping(img_path_kiri)
    segmented_kiri, _ = Removebg(cropped_kiri)
    
    label_kanan, conf_kanan, preds_kanan = PredictEgg(model, segmented_kanan)
    label_kiri, conf_kiri, preds_kiri = PredictEgg(model, segmented_kiri)
    
    print(f"\nPrediksi Kanan: {label_kanan} ({conf_kanan:.2f}%)")
    print(f"Prediksi Kiri: {label_kiri} ({conf_kiri:.2f}%)")
    print(f"Berat: {berat}g")
    
    avg_preds = (preds_kanan[0] + preds_kiri[0]) / 2
    
    classes = ["Grade A", "Grade B", "Grade C"]
    initial_class_id = np.argmax(avg_preds)
    initial_label = classes[initial_class_id]
    
    print(f"\nPrediksi Rata-rata (sebelum adjust): {initial_label}")
    print(f"  Grade A: {avg_preds[0]*100:.2f}%")
    print(f"  Grade B: {avg_preds[1]*100:.2f}%")
    print(f"  Grade C: {avg_preds[2]*100:.2f}%")
    
    adjusted_preds = adjust_confidence_by_weight(
        avg_preds, 
        initial_label, 
        berat
    )
    
    final_class_id = np.argmax(adjusted_preds)
    final_label = classes[final_class_id]
    final_conf = adjusted_preds[final_class_id] * 100
    
    print(f"\nPrediksi Akhir (setelah adjust): {final_label}")
    print(f"  Grade A: {adjusted_preds[0]*100:.2f}%")
    print(f"  Grade B: {adjusted_preds[1]*100:.2f}%")
    print(f"  Grade C: {adjusted_preds[2]*100:.2f}%")
    
    return final_label, final_conf, cropped_kanan, cropped_kiri


def save_and_upload(cropped_kanan, cropped_kiri, berat, final_label, final_conf):
    """Simpan ke database dan upload via API untuk broadcast ke WebSocket"""
    os.makedirs("images", exist_ok=True)
    
    db = SessionLocal()
    next_id = db.query(Telur).count() + 1
    db.close()
    
    save_path_kanan = f"images/image_kanan_{next_id}.jpg"
    save_path_kiri = f"images/image_kiri_{next_id}.jpg"
    
    cv2.imwrite(save_path_kanan, cropped_kanan)
    cv2.imwrite(save_path_kiri, cropped_kiri)
    
    # Upload via API agar broadcast ke semua WebSocket client
    try:
        with open(save_path_kanan, 'rb') as f_kanan, open(save_path_kiri, 'rb') as f_kiri:
            files = {
                'file_kanan': (os.path.basename(save_path_kanan), f_kanan, 'image/jpeg'),
                'file_kiri': (os.path.basename(save_path_kiri), f_kiri, 'image/jpeg')
            }
            data = {
                'berat': berat,
                'grade': final_label,
                'confidence': final_conf
            }
            
            response = requests.post(API_URL, files=files, data=data)
            
            if response.status_code == 200:
                result = response.json()
                print(f"\nData berhasil disimpan dan di-broadcast!")
                print(f"ID: {result['id']}")
                print(f"Status: {result['status']}")
                return True
            else:
                print(f"\nGagal upload: {response.status_code}")
                print(response.text)
                return False
                
    except Exception as e:
        print(f"\nError saat upload: {e}")
        print("Data hanya tersimpan lokal, tidak ter-broadcast ke dashboard")
        return False


def main():
    print("="*60)
    print("SISTEM SORTASI TELUR - MODE CONTINUOUS")
    print("="*60)
    print("Ketik 'exit' atau 'quit' untuk keluar")
    print("="*60)
    
    # Load model sekali di awal
    print("\nMemuat model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model berhasil dimuat!")
    
    while True:
        try:
            print("\n" + "="*60)
            
            # Input path gambar kanan
            img_path_kanan = input("\nMasukkan path gambar sisi KANAN: ").strip()
            if img_path_kanan.lower() in ['exit', 'quit', 'q']:
                print("\nTerima kasih! Program selesai.")
                break
            
            # Validasi file kanan
            if not os.path.exists(img_path_kanan):
                print(f"Error: File tidak ditemukan: {img_path_kanan}")
                continue
            
            # Input path gambar kiri
            img_path_kiri = input("Masukkan path gambar sisi KIRI: ").strip()
            if img_path_kiri.lower() in ['exit', 'quit', 'q']:
                print("\nTerima kasih! Program selesai.")
                break
            
            # Validasi file kiri
            if not os.path.exists(img_path_kiri):
                print(f"Error: File tidak ditemukan: {img_path_kiri}")
                continue
            
            # Input berat
            berat_input = input("Masukkan berat telur (gram): ").strip()
            if berat_input.lower() in ['exit', 'quit', 'q']:
                print("\nTerima kasih! Program selesai.")
                break
            
            try:
                berat_input = float(berat_input)
            except ValueError:
                print("Error: Berat harus berupa angka!")
                continue
            
            # Proses prediksi
            print("\nMemproses gambar...")
            final_label, final_conf, cropped_kanan, cropped_kiri = process_both_sides(
                model, 
                img_path_kanan, 
                img_path_kiri, 
                berat_input
            )
            
            print(f"\n{'='*60}")
            print(f"HASIL AKHIR: {final_label} ({final_conf:.2f}%)")
            print(f"{'='*60}")
            
            # Simpan dan upload
            success = save_and_upload(cropped_kanan, cropped_kiri, berat_input, final_label, final_conf)
            
            if success:
                print("\nData telah muncul di dashboard secara real-time!")
            
        except KeyboardInterrupt:
            print("\n\nProgram dihentikan oleh user.")
            break
        except Exception as e:
            print(f"\nTerjadi error: {e}")
            print("Silakan coba lagi...")
            continue
    
    print("\nProgram selesai. Sampai jumpa!")


if __name__ == "__main__":
    main()