import cv2
import numpy as np
import os
from pathlib import Path
import pandas as pd
import random

# Path input dan output
INPUT_DIR = Path(r"C:\Users\hilmi\CITRA TELUR\GABUNGAN BARU_MASKED")
OUTPUT_DIR = Path(r"C:\Users\hilmi\CITRA TELUR\GABUNGAN BARU_MASKED_AUG")
EXCEL_OUTPUT = OUTPUT_DIR / "data_telur.xlsx"

# Fungsi untuk generate berat berdasarkan grade
def generate_weight(grade):
    if grade == "GRADE A":
        # Mayoritas di 63-68, range 63-72
        if random.random() < 0.7:  # 70% kemungkinan di range mayoritas
            return round(random.uniform(63, 68), 2)
        else:
            return round(random.uniform(68, 72), 2)
    
    elif grade == "GRADE B":
        # Mayoritas di 58-65, range 57-68
        if random.random() < 0.7:
            return round(random.uniform(58, 65), 2)
        else:
            if random.random() < 0.5:
                return round(random.uniform(57, 58), 2)
            else:
                return round(random.uniform(65, 68), 2)
    
    elif grade == "GRADE C":
        # Mayoritas di 46-58, range 43-65
        if random.random() < 0.7:
            return round(random.uniform(46, 58), 2)
        else:
            if random.random() < 0.5:
                return round(random.uniform(43, 46), 2)
            else:
                return round(random.uniform(58, 65), 2)
    
    return 0

# Jenis augmentasi
def augment_image(img):
    augmented = []

    # 1. Flip horizontal
    flip_h = cv2.flip(img, 1)
    augmented.append(('flipH', flip_h))

    # 2. Flip vertical
    flip_v = cv2.flip(img, 0)
    augmented.append(('flipV', flip_v))

    # 3. Rotasi 90 derajat
    rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    augmented.append(('rot90', rot90))

    # 4. Rotasi 180 derajat
    rot180 = cv2.rotate(img, cv2.ROTATE_180)
    augmented.append(('rot180', rot180))

    # 5. Ubah brightness sedikit
    bright = cv2.convertScaleAbs(img, alpha=1.0, beta=30)
    augmented.append(('bright', bright))

    # 6. Ubah kontras sedikit
    contrast = cv2.convertScaleAbs(img, alpha=1.3, beta=0)
    augmented.append(('contrast', contrast))

    return augmented

# List untuk menyimpan data Excel
data_records = []

# Proses setiap folder (Grade A, B, C) 
for grade_folder in INPUT_DIR.iterdir():
    if grade_folder.is_dir():
        output_grade_dir = OUTPUT_DIR / grade_folder.name
        output_grade_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n📂 Memproses folder: {grade_folder.name}")

        for img_file in grade_folder.rglob("*"):
            if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue  # lewati file non-gambar

            img = cv2.imread(str(img_file))
            if img is None:
                print(f"⚠ Tidak bisa membaca: {img_file.name}")
                continue

            base_name = img_file.stem
            grade = grade_folder.name.upper()

            # Simpan gambar asli 
            ori_filename = f"{base_name}_ori{img_file.suffix}"
            cv2.imwrite(str(output_grade_dir / ori_filename), img)
            
            # Tambahkan ke data Excel
            data_records.append({
                'filename': ori_filename,
                'grade': grade,
                'berat': generate_weight(grade)
            })

            # Lakukan augmentasi
            augmented_images = augment_image(img)
            for aug_name, aug_img in augmented_images:
                aug_filename = f"{base_name}_{aug_name}{img_file.suffix}"
                save_path = output_grade_dir / aug_filename
                cv2.imwrite(str(save_path), aug_img)
                
                # Tambahkan ke data Excel
                data_records.append({
                    'filename': aug_filename,
                    'grade': grade,
                    'berat': generate_weight(grade)
                })

        print(f"✅ Selesai augmentasi folder {grade_folder.name}")

# Buat DataFrame dan simpan ke Excel
df = pd.DataFrame(data_records)
df.to_excel(EXCEL_OUTPUT, index=False, sheet_name='Data Telur')

print(f"\n🎉 Semua augmentasi selesai!")
print(f"📊 File Excel disimpan di: {EXCEL_OUTPUT}")
print(f"📈 Total data: {len(data_records)} gambar")