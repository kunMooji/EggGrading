import cv2
import os

# === Konfigurasi ===
input_folder = r"C:\Users\hilmi\CITRA TELUR\GABUNGAN BARU\GRADE A"
output_folder = os.path.join(input_folder, "hasil_resize")
target_size = 224


os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Gagal membaca {filename}")
            continue


        resized = cv2.resize(img, (target_size, target_size))

        # Simpan hasil resize
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, resized)
        print(f"Selesai resize: {filename}")

print("=== Proses resize selesai! Hasil disimpan di folder 'hasil_resize' ===")
