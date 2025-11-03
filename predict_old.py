import tensorflow as tf
import numpy as np
import os
import cv2

# -------------------------------
# Load the trained model safely
# -------------------------------
model_path = "models/plant_disease_model.keras"

print(f"Loading model from {model_path}...")
try:
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully!")
    print("📏 Model input shape:", model.input_shape)
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit()

# -------------------------------
# Dataset directory (optional)
# -------------------------------
data_dir = "dataset/plant village"

if os.path.exists(data_dir):
    try:
        class_names = sorted(os.listdir(data_dir))
        print("✅ Class names loaded from dataset folder.")
    except Exception as e:
        print(f"⚠️ Could not read class names from folder: {e}")
        print("➡️ Using predefined class names instead.")
        class_names = []
else:
    print("⚠️ Dataset folder not found — using predefined class names.")
    class_names = [
        'Apple___Apple_scab',
        'Apple___Black_rot',
        'Apple___Cedar_apple_rust',
        'Apple___healthy',
        'Blueberry___healthy',
        'Cherry___Powdery_mildew',
        'Cherry___healthy',
        'Corn___Cercospora_leaf_spot',
        'Corn___Common_rust',
        'Corn___Northern_Leaf_Blight',
        'Corn___healthy',
        'Grape___Black_rot',
        'Grape___Esca_(Black_Measles)',
        'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
        'Grape___healthy',
        'Orange___Haunglongbing_(Citrus_greening)',
        'Peach___Bacterial_spot',
        'Peach___healthy',
        'Pepper__bell___Bacterial_spot',
        'Pepper__bell___healthy',
        'Potato___Early_blight',
        'Potato___Late_blight',
        'Potato___healthy',
        'Strawberry___Leaf_scorch',
        'Strawberry___healthy',
        'Tomato___Bacterial_spot',
        'Tomato___Early_blight',
        'Tomato___Late_blight',
        'Tomato___Leaf_Mold',
        'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites_Two-spotted_spider_mite',
        'Tomato___Target_Spot',
        'Tomato___Tomato_mosaic_virus',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
        'Tomato___healthy'
    ]

# -------------------------------
# Prediction Function
# -------------------------------
def predict_image(img_path):
    print(f"\n🔍 Predicting: {img_path}")

    # Get model input size automatically
    input_shape = model.input_shape
    if input_shape and len(input_shape) == 4:
        target_size = (input_shape[1], input_shape[2])
    else:
        target_size = (224, 224)  # default

    # Read and preprocess image
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Image not found or unreadable!")
        return
    img = cv2.resize(img, target_size)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Model prediction
    preds = model.predict(img)
    class_idx = np.argmax(preds)
    confidence = np.max(preds) * 100

    if class_names:
        predicted_label = class_names[class_idx]
    else:
        predicted_label = f"Class {class_idx}"

    print(f"✅ Predicted: {predicted_label} ({confidence:.2f}%)")

# -------------------------------
# Run Prediction
# -------------------------------
test_image_path = "test_leaf.jpg"

if os.path.exists(test_image_path):
    predict_image(test_image_path)
else:
    print(f"⚠️ Test image not found: {test_image_path}")
    print("👉 Please place a leaf image named 'test_leaf.jpg' in this folder.")
