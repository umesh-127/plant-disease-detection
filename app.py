import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# -----------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------
st.set_page_config(page_title="🌿 Plant Disease Detection", layout="centered")

# -----------------------------------------------------------
# Background Image + Overlay Styling
# -----------------------------------------------------------
page_bg_img = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: linear-gradient(rgba(0, 0, 0, 0.5), rgba(0, 0, 0, 0.5)),
                      url("https://camo.githubusercontent.com/fe44f6ed112e810177d70457c039aa7542565c2b95659383ca929d52af6a5fc5/68747470733a2f2f63646e2d696d616765732d312e6d656469756d2e636f6d2f6d61782f313230302f312a4673776c46346c5a5051346b545f676b796261635a772e6a706567");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

[data-testid="stSidebar"] {
    background-image: linear-gradient(#ffffffcc, #ffffffcc);
}

.block-container {
    background-color: rgba(255, 255, 255, 0.9);
    padding: 2rem;
    border-radius: 20px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.4);
}

/* Text Styling */
h1, h2, h3, h4, h5, h6, p, label, span, div {
    color: #0a2e0a !important;
    font-weight: 600 !important;
}

.stSuccess, .stInfo, .stWarning, .stError {
    font-weight: bold !important;
    color: black !important;
}
</style>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)

# -----------------------------------------------------------
# App Title
# -----------------------------------------------------------
st.markdown(
    "<h1 style='text-align: center; color: #ffffff; text-shadow: 2px 2px 4px #000;'>🌿 Plant Disease Detection using CNN</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<h4 style='text-align: center; color: #e0f7df;'>Upload a <b>plant leaf image</b> below to identify the disease using a deep learning model.</h4>",
    unsafe_allow_html=True
)

# -----------------------------------------------------------
# Load Model
# -----------------------------------------------------------
MODEL_PATH = "models/plant_disease_model.keras"

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")

# -----------------------------------------------------------
# Define Class Names (Must Match Your Training Order)
# -----------------------------------------------------------
class_names = [
    'Apple___Black_rot',
    'Apple___Scab',
    'Apple___healthy',
    'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight',
    'Corn___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato___Leaf_Mold',
    'Tomato___healthy'
]

# -----------------------------------------------------------
# Upload Section
# -----------------------------------------------------------
st.markdown("<h3 style='color:#004d00;'>📁 Upload a leaf image</h3>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show image preview
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="🖼️ Uploaded image", use_container_width=True)

    # -----------------------------------------------------------
    # Preprocess the Image
    # -----------------------------------------------------------
    st.write("🔄 Processing the image...")
    img = image.resize((128, 128))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize

    # -----------------------------------------------------------
    # Predict Button
    # -----------------------------------------------------------
    if st.button("🔍 Predict"):
        with st.spinner("Analyzing the image... Please wait ⏳"):
            pred = model.predict(img_array)
            predicted_class_index = np.argmax(pred, axis=1)[0]
            confidence = np.max(pred) * 100
            predicted_class_name = class_names[predicted_class_index]

        # -----------------------------------------------------------
        # Display Result
        # -----------------------------------------------------------
        st.success(f"✅ **Prediction:** {predicted_class_name}")
        st.info(f"📊 **Confidence:** {confidence:.2f}%")

        # -----------------------------------------------------------
        # Optional Health Suggestion
        # -----------------------------------------------------------
        if "healthy" in predicted_class_name.lower():
            st.balloons()
            st.success("🌱 The plant looks healthy and green!")
        else:
            st.warning("⚠️ The plant may be infected. Please consult an agricultural expert.")
else:
    st.info("📤 Please upload an image to start detection.")

# -----------------------------------------------------------
# Footer
# -----------------------------------------------------------
st.markdown("<hr style='border: 1px solid #004d00;'>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#ffffff;'>Developed by 🌿 <b>Umesh</b> | Powered by TensorFlow & Streamlit</p>",
    unsafe_allow_html=True
)
