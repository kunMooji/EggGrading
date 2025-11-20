import cv2
import numpy as np
import os
from pathlib import Path

# Path input dan output
INPUT_DIR = r"C:\Users\hilmi\CITRA TELUR\Biliran"
OUTPUT_DIR = r"C:\Users\hilmi\CITRA TELUR\Sekunder"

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

    # ✨ SOLUSI: Erosi untuk memotong tepi yang mengandung garis putih
    kernel_erode = np.ones((3,3), np.uint8)  
    mask = cv2.erode(mask, kernel_erode, iterations=2)
    # Background tetap hitam
    segmented = cv2.bitwise_and(img, img, mask=mask)

    return segmented, mask

def process_folder(grade_folder):
    """
    Memproses semua gambar dalam folder grade tertentu
    """
    input_path = os.path.join(INPUT_DIR, grade_folder)
    output_path = os.path.join(OUTPUT_DIR, grade_folder)
    
    # Buat folder output jika belum ada
    os.makedirs(output_path, exist_ok=True)
    
    # Cek apakah folder input ada
    if not os.path.exists(input_path):
        print(f"⚠️ Folder {input_path} tidak ditemukan!")
        return
    
    # Ambil semua file gambar
    image_files = [f for f in os.listdir(input_path) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    if len(image_files) == 0:
        print(f"⚠️ Tidak ada gambar di folder {grade_folder}")
        return
    
    print(f"\n{'='*60}")
    print(f"Memproses folder: {grade_folder}")
    print(f"Jumlah gambar: {len(image_files)}")
    print(f"{'='*60}")
    
    success_count = 0
    
    for idx, filename in enumerate(image_files, 1):
        try:
            # Baca gambar
            img_path = os.path.join(input_path, filename)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"❌ Gagal membaca: {filename}")
                continue
            
            # Proses segmentasi
            segmented, mask = segmentasi_telur(img)
            
            # Simpan hasil segmentasi
            output_file = os.path.join(output_path, filename)
            cv2.imwrite(output_file, segmented)
            
            success_count += 1
            print(f"✅ [{idx}/{len(image_files)}] {filename} → Berhasil")
            
        except Exception as e:
            print(f"❌ Error pada {filename}: {str(e)}")
    
    print(f"\n📊 Ringkasan {grade_folder}:")
    print(f"   - Berhasil: {success_count}/{len(image_files)}")
    print(f"   - Output: {output_path}\n")

def main():
    """
    Fungsi utama untuk memproses semua folder grade
    """
    print("\n" + "="*60)
    print("FASE 1: MASKING TELUR")
    print("="*60)
    print(f"Input  : {INPUT_DIR}")
    print(f"Output : {OUTPUT_DIR}")
    
    # Daftar folder grade
    grade_folders = ["GRADE A", "GRADE B", "GRADE C"]
    
    # Cek apakah folder input utama ada
    if not os.path.exists(INPUT_DIR):
        print(f"\n❌ ERROR: Folder input tidak ditemukan!")
        print(f"   Path: {INPUT_DIR}")
        return
    
    # Buat folder output utama
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Proses setiap folder grade
    for grade in grade_folders:
        process_folder(grade)
    
    print("="*60)
    print("✅ FASE 1 SELESAI")
    print("="*60)

if __name__ == "__main__":
    main()