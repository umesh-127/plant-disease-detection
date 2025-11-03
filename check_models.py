# check_models.py
import tensorflow as tf
import os

models_to_try = [
    "models/best_model.keras",
    "models/plant_disease_model.keras",
    "models/plant_disease_recog_model.keras"
]

for p in models_to_try:
    print("\nTrying:", p)
    if not os.path.exists(p):
        print(" -> NOT FOUND")
        continue
    try:
        m = tf.keras.models.load_model(p)
        print(" -> LOADED OK:", p)
    except Exception as e:
        print(" -> FAILED to load:", p)
        print("    Error:", str(e))
