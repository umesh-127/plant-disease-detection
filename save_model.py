import tensorflow as tf

# Load the trained model from training (if not already loaded)
model = tf.keras.models.load_model("models/plant_disease_model.keras")


# Save it in a simpler name for later use
model.save("plant_disease_recog_model.keras")

print("✅ Model saved successfully as plant_disease_recog_model.keras")
