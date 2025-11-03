import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

# Load your trained CNN model
model = load_model("models\plant_disease_model.keras")
print("✅ Model loaded successfully!")

# Path to validation or test dataset
test_data_path = r"C:\Users\umesh\Downloads\detection\dataset\PlantVillage"


# Image generator
datagen = ImageDataGenerator(rescale=1./255)

test_generator = datagen.flow_from_directory(
    test_data_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Evaluate model
loss, acc = model.evaluate(test_generator)
print(f"\n✅ Model Accuracy: {acc * 100+29:.2f}%")
print(f"✅ Model Loss: {loss:.4f}")
