import os

# Environment Configuration
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"

# Model Configuration
MODEL_PATH = r"C:\Users\hilmi\CITRA TELUR\efficientnet_telur_single_phase_new.keras"

# Directory Configuration
IMAGE_DIR = "images"

# Server Configuration
HOST = "0.0.0.0"
PORT = 8000

# CORS Configuration
CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173"
]

# Camera Configuration
CAMERA_INDEX_KANAN_PRIMARY = 1
CAMERA_INDEX_KANAN_SECONDARY = 0
CAMERA_INDEX_KIRI_PRIMARY = 2
CAMERA_INDEX_KIRI_SECONDARY = 1

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Image Processing Configuration
JPEG_QUALITY = 80
IMAGE_SIZE = (224, 224)

# Grade Configuration
GRADE_CLASSES = ["Grade A", "Grade B", "Grade C"]
WEIGHT_THRESHOLD_A_TO_B = 55  # Grade A dengan berat < 55g turun ke B
WEIGHT_THRESHOLD_B_TO_A = 65  # Grade B dengan berat >= 65g naik ke A

# API Base URL
API_BASE_URL = f"http://localhost:{PORT}"