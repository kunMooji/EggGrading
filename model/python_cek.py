import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings

import tensorflow as tf
import keras

MODEL_FILE = 'efficientnet_telur_with_weight.keras'

print("="*60)
print("TEST LOADING METHODS")
print("="*60)
print(f"TensorFlow: {tf.__version__}")
print(f"Keras: {keras.__version__}")
print()

# Method 1: Pure Keras
print("Method 1: keras.models.load_model")
try:
    model = keras.models.load_model(MODEL_FILE)
    print("SUCCESS!")
    model.summary()
except Exception as e:
    print(f"FAILED: {e}\n")

# Method 2: TF Keras
print("Method 2: tf.keras.models.load_model")
try:
    model = tf.keras.models.load_model(MODEL_FILE)
    print("SUCCESS!")
    model.summary()
except Exception as e:
    print(f"FAILED: {e}\n")

# Method 3: With compile=False
print("Method 3: keras.saving.load_model")
try:
    from keras.saving import load_model
    model = load_model(MODEL_FILE)
    print("SUCCESS!")
    model.summary()
except Exception as e:
    print(f"FAILED: {e}\n")

# Method 4: Legacy loader
print("Method 4: keras.models.load_model (legacy)")
try:
    model = keras.models.load_model(MODEL_FILE, compile=False)
    print("SUCCESS!")
    model.summary()
except Exception as e:
    print(f"FAILED: {e}\n")

# Method 5: Check if ZIP
print("Method 5: Check ZIP structure")
try:
    import zipfile
    with zipfile.ZipFile(MODEL_FILE, 'r') as z:
        print("File is valid ZIP!")
        print("Contents:")
        for name in z.namelist()[:10]:  # Show first 10 files
            print(f"  - {name}")
except Exception as e:
    print(f"FAILED: {e}\n")

print("="*60)
print("\nKalau semua method gagal, file kemungkinan:")
print("1. Corrupt saat download/transfer")
print("2. Tidak selesai saat save")
print("3. Bukan format Keras yang valid")
print("\nSolusi: Train ulang atau restore dari backup")