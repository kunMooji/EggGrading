import cv2
import os
from datetime import datetime

# Path untuk menyimpan hasil capture
SAVE_DIR = r"C:\Users\hilmi\CITRA TELUR\Captured"
os.makedirs(SAVE_DIR, exist_ok=True)

def main():
    # Buka kamera index 2
    cap = cv2.VideoCapture(2)
    
    if not cap.isOpened():
        print("ERROR: Tidak dapat membuka kamera index 2")
        print("Mencoba kamera index 0...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Tidak ada kamera yang tersedia")
            return
    
    print("="*60)
    print("KAMERA CAPTURE TELUR")
    print("="*60)
    print("Kontrol:")
    print("  SPACE   - Capture gambar")
    print("  Q / ESC - Keluar")
    print("="*60)
    
    capture_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("ERROR: Gagal membaca frame dari kamera")
            break
        
        display = frame.copy()
        
        # Tambahkan info di layar
        cv2.putText(display, "SPACE: Capture | Q: Keluar", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"Captured: {capture_count}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Kamera Capture Telur', display)
        
        key = cv2.waitKey(1) & 0xFF
        
        # SPACE - Capture dan simpan
        if key == ord(' '):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Simpan gambar asli
            original_path = os.path.join(SAVE_DIR, f"original_{timestamp}.jpg")
            cv2.imwrite(original_path, frame)
            
            capture_count += 1
            print(f"Capture {capture_count}: {timestamp}")
            print(f"  - Saved: {original_path}")
        
        # Q atau ESC - Keluar
        elif key == ord('q') or key == ord('Q') or key == 27:
            print("\nMenghentikan kamera...")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("="*60)
    print(f"Total capture: {capture_count}")
    print(f"Hasil disimpan di: {SAVE_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()