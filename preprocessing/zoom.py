import cv2
import os

# === Konfigurasi ===
base_input = r"C:\Users\hilmi\CITRA TELUR\Jessicha\1"
base_output = os.path.join(base_input, "hasil_zoom_1.15")
zoom_factor = 1.65  # zoom in 1.15x

# === Fungsi zoom in tengah ===
def zoom_center(img, zoom_factor=1.0):
    h, w = img.shape[:2]
    new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)

    # Resize (zoom)
    zoomed = cv2.resize(img, (new_w, new_h))

    # Crop tengah supaya ukuran sama dengan asli
    start_x = (new_w - w) // 2
    start_y = (new_h - h) // 2
    cropped = zoomed[start_y:start_y + h, start_x:start_x + w]
    return cropped

# === Proses semua subfolder dan file ===
for root, dirs, files in os.walk(base_input):
    for filename in files:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            input_path = os.path.join(root, filename)
            relative_path = os.path.relpath(root, base_input)
            output_dir = os.path.join(base_output, relative_path)
            os.makedirs(output_dir, exist_ok=True)

            img = cv2.imread(input_path)
            if img is None:
                print(f"Gagal membaca {input_path}")
                continue

            zoomed_img = zoom_center(img, zoom_factor)

            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, zoomed_img)
            print(f"Selesai zoom 1.15x: {relative_path}\\{filename}")

print("=== Proses zoom in 1.15x selesai untuk semua folder! ===")
