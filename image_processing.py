import cv2
import numpy as np
from keras.applications.efficientnet import preprocess_input


def Removebg(img):
    """Remove background dari gambar telur"""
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
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask2 = np.zeros_like(mask)
        mask2[labels == largest_label] = 255
        mask = mask2
    
    kernel_erode = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, kernel_erode, iterations=2)
    
    segmented = cv2.bitwise_and(img, img, mask=mask)
    return segmented, mask


def Cropping(img):
    """Crop dan resize gambar ke 224x224"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        cropped = img.copy()
    else:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        padding = int(0.20 * max(w, h))
        
        x1 = max(x - padding, 0)
        y1 = max(y - padding, 0)
        x2 = min(x + w + padding, img.shape[1])
        y2 = min(y + h + padding, img.shape[0])
        
        cropped = img[y1:y2, x1:x2]
    
    final_img = cv2.resize(cropped, (224, 224))
    return final_img


def PredictEgg(model, img_bgr):
    """Prediksi grade telur"""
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
    """Adjust confidence berdasarkan berat"""
    preds = preds.copy()
    classes = ["Grade A", "Grade B", "Grade C"]
    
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


def process_both_sides(model, frame_kanan, frame_kiri, berat):
    """Process dan prediksi dari kedua sisi"""
    segmented_kanan, _ = Removebg(frame_kanan)
    segmented_kiri, _ = Removebg(frame_kiri)
    
    cropped_kanan = Cropping(segmented_kanan)
    cropped_kiri = Cropping(segmented_kiri)
    
    label_kanan, conf_kanan, preds_kanan = PredictEgg(model, cropped_kanan)
    label_kiri, conf_kiri, preds_kiri = PredictEgg(model, cropped_kiri)
    
    print(f"\nPrediksi Kanan: {label_kanan} ({conf_kanan:.2f}%)")
    print(f"Prediksi Kiri: {label_kiri} ({conf_kiri:.2f}%)")
    print(f"Berat: {berat}g")
    
    avg_preds = (preds_kanan[0] + preds_kiri[0]) / 2
    classes = ["Grade A", "Grade B", "Grade C"]
    initial_class_id = np.argmax(avg_preds)
    initial_label = classes[initial_class_id]
    
    adjusted_preds = adjust_confidence_by_weight(avg_preds, initial_label, berat)
    
    final_class_id = np.argmax(adjusted_preds)
    final_label = classes[final_class_id]
    final_conf = adjusted_preds[final_class_id] * 100
    
    print(f"\nPrediksi Akhir: {final_label} ({final_conf:.2f}%)")
    
    return final_label, final_conf, cropped_kanan, cropped_kiri