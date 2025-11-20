import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'

import tensorflow as tf
import keras
from keras import layers, models, callbacks, optimizers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sns
from pathlib import Path
import time

# === Konfigurasi utama ===
DATASET_DIR = r"C:\Users\msi\Documents\Grading Telur\DataSetAug\AugCropMask"
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE
EPOCHS = 50  # Lebih banyak karena single-phase
MODEL_SAVE_PATH = "efficientnet_telur_single_phase.keras"
VALIDATION_SPLIT = 0.2
SEED = 42

# === EKSPERIMEN: Pilih Learning Rate ===
# Uncomment salah satu untuk eksperimen:
LEARNING_RATE = 5e-5   # LR sangat kecil (SAFE tapi LAMBAT)
# LEARNING_RATE = 1e-4   # LR sedang (balanced)
# LEARNING_RATE = 2e-4   # LR agak besar (risky tapi cepat)

# === Preprocessing untuk EfficientNet ===
def preprocess_input(x):
    return keras.applications.efficientnet.preprocess_input(x)

# === Load dataset dengan PROPER stratified split ===
def make_datasets_stratified(dataset_dir, val_split=0.2, seed=42):
    print("\n" + "=" * 60)
    print("LOADING DATASET (STRATIFIED SPLIT)...")
    print("=" * 60)
    
    # Collect all file paths and labels
    all_files = []
    all_labels = []
    class_names = []
    
    # Scan directory
    dataset_path = Path(dataset_dir)
    class_dirs = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
    
    if len(class_dirs) == 0:
        raise Exception(f"Tidak ada folder di {dataset_dir}")
    
    print("\nFOLDER TERDETEKSI:")
    for class_dir in class_dirs:
        class_name = class_dir.name
        class_names.append(class_name)
        
        # Get all image files
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP')
        image_files = [f for f in class_dir.iterdir() 
                      if f.is_file() and f.suffix in image_extensions]
        
        print(f"  '{class_name}': {len(image_files)} gambar")
        
        # Add to lists
        for img_file in image_files:
            all_files.append(str(img_file))
            all_labels.append(class_name)
    
    # Convert to numpy arrays
    all_files = np.array(all_files)
    all_labels = np.array(all_labels)
    
    print(f"\n✅ KELAS TERDETEKSI: {class_names}")
    print(f"✅ Total gambar: {len(all_files)}")
    
    # STRATIFIED SPLIT menggunakan sklearn
    train_files, val_files, train_labels, val_labels = train_test_split(
        all_files, 
        all_labels,
        test_size=val_split,
        random_state=seed,
        stratify=all_labels
    )
    
    # Create label to index mapping
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    # Convert labels to indices
    train_label_indices = np.array([label_to_idx[label] for label in train_labels])
    val_label_indices = np.array([label_to_idx[label] for label in val_labels])
    
    # Print distribution
    print("\n📊 DISTRIBUSI DATA PER KELAS:")
    print("-" * 60)
    
    print("\nTRAINING SET:")
    for class_name in class_names:
        count = np.sum(train_labels == class_name)
        pct = (count / len(train_labels) * 100)
        print(f"  {class_name:15s}: {count:4d} gambar ({pct:.1f}%)")
    
    print(f"\nVALIDATION SET:")
    for class_name in class_names:
        count = np.sum(val_labels == class_name)
        pct = (count / len(val_labels) * 100)
        print(f"  {class_name:15s}: {count:4d} gambar ({pct:.1f}%)")
    
    print("=" * 60)
    
    # Load and preprocess function
    def load_and_preprocess(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32)
        return img, label
    
    # Convert labels to one-hot
    train_labels_onehot = tf.one_hot(train_label_indices, len(class_names))
    val_labels_onehot = tf.one_hot(val_label_indices, len(class_names))
    
    # Create training dataset
    train_ds = tf.data.Dataset.from_tensor_slices((train_files, train_labels_onehot))
    train_ds = train_ds.shuffle(1000, seed=seed)
    train_ds = train_ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    
    # Create validation dataset
    val_ds = tf.data.Dataset.from_tensor_slices((val_files, val_labels_onehot))
    val_ds = val_ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    
    return train_ds, val_ds, class_names

# === Bangun model dengan SEMUA LAYER TRAINABLE ===
def build_model_single_phase(num_classes):
    """
    SINGLE-PHASE: Semua layer trainable dari awal
    """
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    
    # Preprocessing EfficientNet
    x = preprocess_input(inputs)
    
    # Base model: EfficientNetB0
    base_model = keras.applications.EfficientNetB0(
        include_top=False,
        input_tensor=x,
        weights="imagenet"
    )
    
    # KUNCI: Semua layer TRAINABLE dari awal!
    base_model.trainable = True
    
    # Head
    x = layers.GlobalAveragePooling2D(name="gap")(base_model.output)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
    
    model = models.Model(inputs, outputs, name="EfficientNetB0_SinglePhase")
    
    print("\n" + "=" * 60)
    print("🔥 SINGLE-PHASE TRAINING MODE")
    print("=" * 60)
    print(f"✅ Base model: Semua layer TRAINABLE dari awal")
    print(f"✅ Total trainable layers: {sum([1 for l in base_model.layers if l.trainable])}")
    print(f"✅ Learning rate: {LEARNING_RATE}")
    print("=" * 60)
    
    return model, base_model

# === Kompilasi ===
def compile_model(model, lr):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

# === Callback ===
def get_callbacks():
    return [
        callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH,
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=20,  # Lebih sabar karena learning lambat
            restore_best_weights=True,
            verbose=1,
            mode="max"
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=8,
            min_lr=1e-7,
            verbose=1
        )
    ]

# === Plot training history ===
def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    ax1.plot(epochs_range, acc, 'b-', label='Training Accuracy', linewidth=2)
    ax1.plot(epochs_range, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Single-Phase Training: Accuracy', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss
    ax2.plot(epochs_range, loss, 'b-', label='Training Loss', linewidth=2)
    ax2.plot(epochs_range, val_loss, 'r-', label='Validation Loss', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Single-Phase Training: Loss', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history_single_phase.png', dpi=300, bbox_inches='tight')
    print("\n✅ Grafik disimpan: training_history_single_phase.png")
    plt.close()

# === Evaluasi ===
def evaluate_model(model, val_ds, class_names):
    print("\n" + "=" * 60)
    print("EVALUASI MODEL")
    print("=" * 60)
    
    # Evaluasi
    results = model.evaluate(val_ds, verbose=1)
    print(f"\n✅ Validation Loss: {results[0]:.4f}")
    print(f"✅ Validation Accuracy: {results[1]:.4f} ({results[1]*100:.2f}%)")
    
    # Prediksi
    y_true = []
    y_pred = []
    
    for images, labels in val_ds:
        predictions = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))
    
    # Classification report
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Single Phase', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix_single_phase.png', dpi=300, bbox_inches='tight')
    print("\n✅ Confusion matrix disimpan: confusion_matrix_single_phase.png")
    plt.close()
    
    # Akurasi per kelas
    print("\n" + "=" * 60)
    print("AKURASI PER KELAS")
    print("=" * 60)
    
    for i, name in enumerate(class_names):
        total = int(cm.sum(axis=1)[i])
        if total == 0:
            print(f"  {name:15s}: ⚠ TIDAK ADA DATA di validation set!")
        else:
            correct = int(cm[i, i])
            acc = correct / total
            print(f"  {name:15s}: {acc*100:.2f}% ({correct}/{total})")
    
    return results[1]

# === Training pipeline SINGLE-PHASE ===
def train_pipeline_single_phase():
    print("\n" + "=" * 70)
    print(" " * 10 + "🥚 SINGLE-PHASE TRAINING EXPERIMENT 🥚")
    print("=" * 70)
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Max Epochs: {EPOCHS}")
    print("=" * 70)
    
    # Load dataset
    train_ds, val_ds, class_names = make_datasets_stratified(
        DATASET_DIR, 
        val_split=VALIDATION_SPLIT, 
        seed=SEED
    )
    
    # Build model - SEMUA TRAINABLE
    model, base_model = build_model_single_phase(num_classes=len(class_names))
    compile_model(model, lr=LEARNING_RATE)
    
    print("\n" + "=" * 60)
    print("ARSITEKTUR MODEL")
    print("=" * 60)
    model.summary()
    
    print(f"\n📌 Total layers di base model: {len(base_model.layers)}")
    print(f"📌 Trainable layers: {sum([1 for l in model.layers if l.trainable])}")
    print(f"📌 Trainable parameters: {model.count_params():,}")
    
    # SINGLE-PHASE TRAINING
    print("\n" + "=" * 60)
    print("🚀 MULAI SINGLE-PHASE TRAINING")
    print("=" * 60)
    print("⚠  Catatan: Training mungkin lambat di awal karena LR kecil")
    print("⚠  Semua layer (termasuk head) ditraining dengan LR yang sama")
    print("=" * 60)
    
    start_time = time.time()
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=get_callbacks(),
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    # Plot history
    plot_history(history)
    
    # Evaluasi final
    final_accuracy = evaluate_model(model, val_ds, class_names)
    
    # Simpan model
    model.save(MODEL_SAVE_PATH)
    
    # Summary
    print("\n" + "=" * 70)
    print(" " * 15 + "📊 EXPERIMENT SUMMARY 📊")
    print("=" * 70)
    print(f"Training Strategy: SINGLE-PHASE")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Total Epochs Trained: {len(history.history['accuracy'])}")
    print(f"Training Time: {training_time/60:.1f} minutes ({training_time/3600:.2f} hours)")
    print(f"Final Validation Accuracy: {final_accuracy*100:.2f}%")
    print(f"Best Validation Accuracy: {max(history.history['val_accuracy'])*100:.2f}%")
    print("=" * 70)
    
    # Analisis grafik
    print("\n📈 ANALISIS GRAFIK:")
    acc_history = history.history['val_accuracy']
    
    # Cek convergence speed
    epoch_to_80 = next((i for i, acc in enumerate(acc_history) if acc >= 0.80), None)
    epoch_to_90 = next((i for i, acc in enumerate(acc_history) if acc >= 0.90), None)
    
    if epoch_to_80:
        print(f"   ✅ Mencapai 80% accuracy di epoch: {epoch_to_80 + 1}")
    else:
        print(f"   ⚠  Tidak mencapai 80% accuracy")
    
    if epoch_to_90:
        print(f"   ✅ Mencapai 90% accuracy di epoch: {epoch_to_90 + 1}")
    else:
        print(f"   ⚠  Tidak mencapai 90% accuracy")
    
    # Cek stability
    last_10_std = np.std(acc_history[-10:])
    print(f"   📊 Stabilitas (std dev 10 epoch terakhir): {last_10_std:.4f}")
    
    if last_10_std < 0.01:
        print(f"   ✅ Training sangat stabil")
    elif last_10_std < 0.02:
        print(f"   ✅ Training cukup stabil")
    else:
        print(f"   ⚠  Training masih fluktuatif")
    
    print("=" * 70)
    
    return model, class_names, final_accuracy, training_time

if _name_ == "_main_":
    try:
        print("\n" + "🔬" * 35)
        print("EKSPERIMEN: SINGLE-PHASE TRAINING")
        print("Tujuan: Membandingkan dengan two-phase training")
        print("Hipotesis: Grafik lebih smooth, tapi konvergen lebih lambat")
        print("🔬" * 35)
        
        model, class_names, accuracy, training_time = train_pipeline_single_phase()
        
        print("\n" + "=" * 70)
        print(" " * 20 + "🎯 HASIL EKSPERIMEN 🎯")
        print("=" * 70)
        
        if accuracy >= 0.93:
            print(" " * 15 + "✅ EXCELLENT! Single-phase berhasil!")
        elif accuracy >= 0.88:
            print(" " * 15 + "✅ GOOD! Hasil cukup memuaskan")
        elif accuracy >= 0.80:
            print(" " * 15 + "⚠  OK - Masih bisa ditingkatkan")
        else:
            print(" " * 15 + "❌ Perlu improvement - coba naikkan LR")
        
        print(f"\n{' '*15}Akurasi Final: {accuracy*100:.2f}%")
        print(f"{' '*15}Waktu Training: {training_time/3600:.2f} jam")
        print("=" * 70)
        
        print("\n💡 TIPS UNTUK EKSPERIMEN LANJUTAN:")
        print("   1. Coba LR = 1e-4 untuk konvergen lebih cepat")
        print("   2. Coba LR = 2e-4 untuk lebih agresif (hati-hati overfitting)")
        print("   3. Bandingkan grafik dengan two-phase training")
        print("   4. Perhatikan: waktu training, akurasi final, stabilitas")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()