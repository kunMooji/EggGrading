import cv2
import os
import numpy as np
import random
import pandas as pd
from openpyxl import Workbook

# ===============================
# KONFIGURASI PATH
# ===============================
input_dir = r'C:\Users\hilmi\CITRA TELUR\GABUNGAN BARU_MASKED'
output_dir = r'C:\Users\hilmi\CITRA TELUR\GABUNGAN BARU_MASKED_AUG_STRUCTURED'
excel_output = os.path.join(output_dir, 'data_augmentasi_terstruktur.xlsx')

target_size = (224, 224)
rotation_angle = 15  # Sudut rotasi default

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ===============================
# FUNGSI GENERATE BERAT RANDOM
# ===============================
def get_random_weight(grade):
    """Generate berat random sesuai grade"""
    grade_lower = grade.lower()
    
    if 'c' in grade_lower:
        return random.randint(43, 55)
    elif 'b' in grade_lower:
        return random.randint(56, 64)
    elif 'a' in grade_lower:
        return random.randint(65, 72)
    else:
        return random.randint(43, 72)

# ===============================
# FUNGSI AUGMENTASI
# ===============================
def flip_image(img):
    """Flip horizontal"""
    return cv2.flip(img, 1)

def rotate_image(img, angle=15):
    """Rotasi gambar"""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

def adjust_brightness(img, offset=15):
    """Tambah brightness"""
    img = img.astype(np.int16)
    img += offset
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)

# ===============================
# SIAPKAN DATA EXCEL
# ===============================
all_data = []

# ===============================
# PROSES SETIAP KELAS
# ===============================
for grade in os.listdir(input_dir):
    grade_path = os.path.join(input_dir, grade)
    if not os.path.isdir(grade_path):
        continue

    # Buat folder output untuk grade ini
    output_grade = os.path.join(output_dir, grade)
    os.makedirs(output_grade, exist_ok=True)
    
    # Buat subfolder untuk setiap jenis augmentasi
    output_asli = os.path.join(output_grade, 'asli')
    output_flip = os.path.join(output_grade, 'flipping')
    output_rotate = os.path.join(output_grade, 'rotate')
    output_bright = os.path.join(output_grade, 'brightness')
    
    os.makedirs(output_asli, exist_ok=True)
    os.makedirs(output_flip, exist_ok=True)
    os.makedirs(output_rotate, exist_ok=True)
    os.makedirs(output_bright, exist_ok=True)

    # Ambil semua file gambar
    files = [f for f in os.listdir(grade_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    total_files = len(files)

    print(f"\n{'='*60}")
    print(f"🔵 Memproses {grade} ({total_files} gambar)")
    print(f"{'='*60}")

    for idx, filename in enumerate(files, 1):
        img_path = os.path.join(grade_path, filename)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"⚠️ Gagal membaca {img_path}")
            continue
        
        # Resize ke target size
        img = cv2.resize(img, target_size)
        
        # Nama file tanpa ekstensi
        name_only = os.path.splitext(filename)[0]
        ext = os.path.splitext(filename)[1]
        
        # 1️⃣ SIMPAN ASLI
        asli_name = f"{name_only}_asli{ext}"
        cv2.imwrite(os.path.join(output_asli, asli_name), img)
        all_data.append({
            'filename': asli_name,
            'grade': grade,
            'augmentasi': 'asli',
            'berat (gram)': get_random_weight(grade)
        })
        
        # 2️⃣ SIMPAN FLIPPING
        img_flip = flip_image(img)
        flip_name = f"{name_only}_flip{ext}"
        cv2.imwrite(os.path.join(output_flip, flip_name), img_flip)
        all_data.append({
            'filename': flip_name,
            'grade': grade,
            'augmentasi': 'flipping',
            'berat (gram)': get_random_weight(grade)
        })
        
        # 3️⃣ SIMPAN ROTATE
        img_rotate = rotate_image(img, rotation_angle)
        rotate_name = f"{name_only}_rotate{ext}"
        cv2.imwrite(os.path.join(output_rotate, rotate_name), img_rotate)
        all_data.append({
            'filename': rotate_name,
            'grade': grade,
            'augmentasi': 'rotate',
            'berat (gram)': get_random_weight(grade)
        })
        
        # 4️⃣ SIMPAN BRIGHTNESS
        img_bright = adjust_brightness(img, offset=15)
        bright_name = f"{name_only}_bright{ext}"
        cv2.imwrite(os.path.join(output_bright, bright_name), img_bright)
        all_data.append({
            'filename': bright_name,
            'grade': grade,
            'augmentasi': 'brightness',
            'berat (gram)': get_random_weight(grade)
        })
        
        if idx % 50 == 0:
            print(f"  ⏳ Progress: {idx}/{total_files} gambar...")
    
    print(f"  ✅ Selesai! Total: {total_files * 4} gambar (asli + 3 augmentasi)")

# ===============================
# SIMPAN EXCEL
# ===============================
print(f"\n{'='*60}")
print(f"💾 Menyimpan data ke Excel...")
df = pd.DataFrame(all_data)
df.to_excel(excel_output, index=False)

print(f"\n{'='*60}")
print(f"🎉 SELESAI!")
print(f"{'='*60}")
print(f"📂 Folder output: {output_dir}")
print(f"📊 File Excel: {excel_output}")
print(f"📈 Total data: {len(df)} baris")
print(f"{'='*60}")

# ===============================
# STATISTIK
# ===============================
print("\n📊 STATISTIK AUGMENTASI:")
print(f"{'='*60}")
for grade in df['grade'].unique():
    grade_data = df[df['grade'] == grade]
    print(f"\n🔹 {grade}:")
    print(f"   Total gambar: {len(grade_data)}")
    for aug_type in ['asli', 'flipping', 'rotate', 'brightness']:
        count = len(grade_data[grade_data['augmentasi'] == aug_type])
        print(f"   - {aug_type.capitalize()}: {count} gambar")
    
    berat = grade_data['berat (gram)']
    print(f"   Berat: {berat.min()}-{berat.max()} gram (rata-rata: {berat.mean():.1f} gram)")

print(f"\n{'='*60}")
print("📋 STRUKTUR FOLDER:")
print(f"{'='*60}")
print(f"{output_dir}/")
for grade in df['grade'].unique():
    print(f"├── {grade}/")
    print(f"│   ├── asli/ (gambar original)")
    print(f"│   ├── flipping/ (horizontal flip)")
    print(f"│   ├── rotate/ (rotasi {rotation_angle}°)")
    print(f"│   └── brightness/ (brightness +15)")

print(f"\n📋 Contoh 10 data pertama:")
print(df.head(10).to_string(index=False))