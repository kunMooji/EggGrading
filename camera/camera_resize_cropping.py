import cv2
import os
import numpy as np
from datetime import datetime

# ==========================
# 🔧 KONFIGURASI
# ==========================
SAVE_DIR = r"C:\Users\hilmi\Project_S5\foto webccam"
CAMERA_INDEX = 1
FINAL_SIZE = (224, 224) 
os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    print("Gagal membuka kamera.")
    exit()

def nothing(x):
    pass

cv2.namedWindow("Webcam 1:1")
cv2.createTrackbar("Zoom (%)", "Webcam 1:1", 100, 200, nothing)

print("Tekan [SPASI] untuk ambil foto, atau [ESC] untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera.")
        break

    h, w = frame.shape[:2]
    zoom_percent = cv2.getTrackbarPos("Zoom (%)", "Webcam 1:1")
    zoom = zoom_percent / 100.0 

    # ==== Ambil warna background dari pinggiran frame ====
    top = frame[0:20, :, :]
    bottom = frame[-20:, :, :]
    left = frame[:, 0:20, :]
    right = frame[:, -20:, :]
    border_sample = np.vstack([
        top.reshape(-1, 3),
        bottom.reshape(-1, 3),
        left.reshape(-1, 3),
        right.reshape(-1, 3)
    ])
    bg_color = np.median(border_sample, axis=0).astype(np.uint8)
    bg_color = tuple(int(c) for c in bg_color)

    # ======= Proses Zoom =======
    if zoom < 1.0:
        # Zoom out → perkecil dan isi border dengan warna latar
        new_w = int(w * zoom)
        new_h = int(h * zoom)
        resized = cv2.resize(frame, (new_w, new_h))
        canvas = cv2.copyMakeBorder(
            resized,
            (h - new_h)//2, (h - new_h + 1)//2,
            (w - new_w)//2, (w - new_w + 1)//2,
            cv2.BORDER_CONSTANT, value=bg_color
        )
        zoomed_frame = canvas
    else:
        # Zoom in → crop tengah
        new_w = int(w / zoom)
        new_h = int(h / zoom)
        start_x = (w - new_w) // 2
        start_y = (h - new_h) // 2
        zoomed_frame = frame[start_y:start_y + new_h, start_x:start_x + new_w]
        zoomed_frame = cv2.resize(zoomed_frame, (w, h))

    # ======= Crop 1:1 dari tengah =======
    size = min(h, w)
    sx = w // 2 - size // 2
    sy = h // 2 - size // 2
    square_frame = zoomed_frame[sy:sy + size, sx:sx + size]

    # ======= Preview 400x400 =======
    preview = cv2.resize(square_frame, (400, 400))
    cv2.imshow("Webcam 1:1", preview)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == 32:  # SPASI
        # ✅ Resize otomatis ke 224x224 sebelum disimpan
        final_img = cv2.resize(square_frame, FINAL_SIZE, interpolation=cv2.INTER_AREA)
        filename = f"foto_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = os.path.join(SAVE_DIR, filename)
        cv2.imwrite(filepath, final_img)
        print(f"✅ Foto tersimpan (224x224) di: {filepath}")

cap.release()
cv2.destroyAllWindows()
