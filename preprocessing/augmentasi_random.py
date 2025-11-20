import cv2
import os
import numpy as np
import random
from openpyxl import Workbook, load_workbook
import pandas as pd

# ===============================
# KONFIGURASI PATH
# ===============================
input_dir = r'C:\Users\hilmi\CITRA TELUR\GABUNGAN BARU_MASKED'
output_dir = r'C:\Users\hilmi\CITRA TELUR\GABUNGAN BARU_MASKED_AUG'
excel_output = os.path.join(output_dir, 'data_lbp_aug.xlsx')

target_size = (224, 224)
target_count = 800  # 🔹 Jumlah gambar per kelas yang diinginkan

rotation_angles = list(range(-180, 185, 5))

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ===============================
# FUNGSI GENERATE BERAT RANDOM
# ===============================
def get_random_weight(grade):
    """Generate berat random sesuai grade"""
    grade_lower = grade.lower()
    
    if 'c' in grade_lower:
        return random.randint(43, 65)
    elif 'b' in grade_lower:
        return random.randint(56, 64)
    elif 'a' in grade_lower:
        return random.randint(58, 72)
    else:
        # Default jika grade tidak dikenali
        return random.randint(43, 70)

# ===============================
# FUNGSI AUGMENTASI
# ===============================
def adjust_brightness(img):
    """Ubah kecerahan gambar dengan penyesuaian kecil"""
    offset = random.choice([-2, -1, 1, 2, 3])
    img = img.astype(np.int16)
    img += offset
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)

def rotate_image(img, angle):
    """Putar gambar sesuai sudut tertentu"""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

def random_augment(img):
    """Kombinasi augmentasi acak"""
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    if random.random() < 0.7:
        img = rotate_image(img, random.choice(rotation_angles))
    if random.random() < 0.7:
        img = adjust_brightness(img)
    return img

# ===============================
# SIAPKAN EXCEL BARU
# ===============================
new_data = []

# ===============================
# PROSES SETIAP KELAS
# ===============================
for kelas in os.listdir(input_dir):
    kelas_path = os.path.join(input_dir, kelas)
    if not os.path.isdir(kelas_path):
        continue

    output_kelas = os.path.join(output_dir, kelas)
    os.makedirs(output_kelas, exist_ok=True)

    files = [f for f in os.listdir(kelas_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    count_asli = len(files)

    print(f"\n🟡 Kelas '{kelas}' punya {count_asli} gambar asli")

    # === Simpan versi asli ===
    for filename in files:
        img_path = os.path.join(kelas_path, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Gagal baca {img_path}")
            continue
        
        img = cv2.resize(img, target_size)
        cv2.imwrite(os.path.join(output_kelas, filename), img)
        
        # Generate berat random sesuai grade (kelas)
        grade = kelas
        berat = get_random_weight(grade)
        
        new_data.append({
            'filename': filename,
            'grade': grade,
            'berat (gram)': berat
        })

    # === Tambah augmentasi sampai target_count ===
    if count_asli >= target_count:
        print(f"✅ Kelas '{kelas}' sudah cukup ({count_asli} >= {target_count})")
        continue

    needed = target_count - count_asli
    print(f"🔧 Membuat {needed} gambar tambahan untuk '{kelas}'...")

    i = 0
    while i < needed:
        src_name = random.choice(files)
        src_path = os.path.join(kelas_path, src_name)
        img = cv2.imread(src_path)
        if img is None:
            continue
        
        img = cv2.resize(img, target_size)
        aug_img = random_augment(img)

        save_name = f"aug_{i+1}_{src_name}"
        save_path = os.path.join(output_kelas, save_name)
        cv2.imwrite(save_path, aug_img)

        # Generate berat random sesuai grade (kelas)
        grade = kelas
        berat = get_random_weight(grade)
        
        new_data.append({
            'filename': save_name,
            'grade': grade,
            'berat (gram)': berat
        })

        i += 1

    total_final = len(os.listdir(output_kelas))
    print(f"✅ Kelas '{kelas}' selesai: total {total_final} gambar")

# ===============================
# SIMPAN EXCEL BARU
# ===============================
print(f"\n💾 Menyimpan data ke Excel...")
df_new = pd.DataFrame(new_data)
df_new.to_excel(excel_output, index=False)

print(f"\n{'='*60}")
print(f"🎉 SELESAI!")
print(f"📂 Gambar augmentasi: {output_dir}")
print(f"📊 File Excel baru: {excel_output}")
print(f"📈 Total data di Excel: {len(df_new)} baris")
print(f"{'='*60}")

# ===============================
# TAMPILKAN CONTOH DATA & STATISTIK
# ===============================
print("\n📋 Contoh 10 data pertama di Excel baru:")
print(df_new.head(10).to_string(index=False))

print("\n📊 Statistik Berat per Grade:")
for grade in df_new['grade'].unique():
    grade_data = df_new[df_new['grade'] == grade]['berat (gram)']
    print(f"\n  Grade {grade}:")
    print(f"    - Min: {grade_data.min()} gram")
    print(f"    - Max: {grade_data.max()} gram")
    print(f"    - Rata-rata: {grade_data.mean():.2f} gram")
    print(f"    - Total data: {len(grade_data)}")