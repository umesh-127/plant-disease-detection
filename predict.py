import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load the correct model file
model = tf.keras.models.load_model("models/best_model.keras")

# Example: class labels
with open("models/class_indices.json") as f:
    import json
    class_indices = json.load(f)
classes = list(class_indices.keys())

# Function to predict
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    predictions = model.predict(img_array)
    predicted_class = classes[np.argmax(predictions)]
    print(f"Predicted Class: {predicted_class}")

# Example usage:
predict_image("test_leaf.jpg")
