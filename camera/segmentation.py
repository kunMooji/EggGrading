import cv2
import numpy as np
import os
from pathlib import Path

# Path input dan output
INPUT_DIR = r"C:\Users\hilmi\CITRA TELUR\Captured"
OUTPUT_DIR = r"C:\Users\hilmi\CITRA TELUR\Captured_mask"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_SIZE = 224

def crop_to_square(img):
    """Crop gambar menjadi 1:1 (square) dari tengah"""
    h, w = img.shape[:2]
    
    if h > w:
        start = (h - w) // 2
        end = start + w
        return img[start:end, :]
    elif w > h:
        # Potong lebar
        start = (w - h) // 2
        end = start + h
        return img[:, start:end]
    else:
        return img

def segmentasi_telur(img):
    """Segmentasi telur menggunakan HSV color space"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Mask berdasarkan value (kecerahan)
    mask_val = (v < 230) & (v > 40)
    mask_val = mask_val.astype(np.uint8) * 255

    # Mask berdasarkan warna (kuning-oranye)
    lower = np.array([5, 40, 40])
    upper = np.array([35, 255, 255])
    mask_color = cv2.inRange(hsv, lower, upper)

    # Gabungkan kedua mask
    mask = cv2.bitwise_and(mask_color, mask_val)

    # Morphological operations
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
    
    # Apply mask ke gambar original
    segmented = cv2.bitwise_and(img, img, mask=mask)

    return segmented, mask

def process_image(image_path):
    """Process single image: crop, resize, dan segmentasi"""
    # Baca gambar
    img = cv2.imread(image_path)
    if img is None:
        print(f"ERROR: Tidak dapat membaca {image_path}")
        return False
    
    # 1. Crop ke 1:1
    img_square = crop_to_square(img)
    
    # 2. Resize ke 224x224
    img_resized = cv2.resize(img_square, (TARGET_SIZE, TARGET_SIZE))
    
    # 3. Segmentasi
    img_masked, mask = segmentasi_telur(img_resized)
    
    # Simpan hasil
    filename = Path(image_path).stem
    output_path = os.path.join(OUTPUT_DIR, f"{filename}_processed.jpg")
    mask_path = os.path.join(OUTPUT_DIR, f"{filename}_mask.jpg")
    
    cv2.imwrite(output_path, img_masked)
    cv2.imwrite(mask_path, mask)
    
    return True

def main():
    print("="*60)
    print("PROCESSING GAMBAR TELUR")
    print("="*60)
    print(f"Input  : {INPUT_DIR}")
    print(f"Output : {OUTPUT_DIR}")
    print(f"Target : {TARGET_SIZE}x{TARGET_SIZE} (1:1)")
    print("="*60)
    
    # Cari semua file gambar dengan prefix "original_"
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(Path(INPUT_DIR).glob(f"original_{ext}"))
    
    if not image_files:
        print("Tidak ada gambar yang ditemukan di folder Captured")
        print("Pastikan file dimulai dengan 'original_'")
        return
    
    print(f"Ditemukan {len(image_files)} gambar\n")
    
    success_count = 0
    for idx, img_path in enumerate(image_files, 1):
        print(f"[{idx}/{len(image_files)}] Processing: {img_path.name}... ", end="")
        if process_image(str(img_path)):
            success_count += 1
            print("OK")
        else:
            print("FAILED")
    
    print("\n" + "="*60)
    print(f"Selesai! {success_count}/{len(image_files)} gambar berhasil diproses")
    print(f"Hasil disimpan di: {OUTPUT_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()