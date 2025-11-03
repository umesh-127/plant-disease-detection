# report_confusion.py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
import os

model = load_model("models/plant_disease_model.keras")
test_data_path = r"C:\Users\umesh\Downloads\detection\dataset\PlantVillage"
if not os.path.exists(test_data_path):
    test_data_path = r"C:\Users\umesh\Downloads\detection\dataset\PlantVillage"

datagen = ImageDataGenerator(rescale=1./255)
test_generator = datagen.flow_from_directory(
    test_data_path,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

y_true = test_generator.classes
class_names = list(test_generator.class_indices.keys())

y_prob = model.predict(test_generator, verbose=1)
y_pred = np.argmax(y_prob, axis=1)

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=False, fmt='d', xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix")
plt.ylabel("True")
plt.xlabel("Predicted")
plt.tight_layout()
plt.show()
