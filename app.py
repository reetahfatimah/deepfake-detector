import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("deepfake_cbam_model.h5", safe_mode=False)

model = load_model()

st.title("🔍 Deepfake Image Detector")
st.write("Upload a face image to check if it is Real or Fake.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((64, 64))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction >= 0.5:
        st.error(f"⚠️ FAKE — Confidence: {prediction*100:.1f}%")
    else:
        st.success(f"✅ REAL — Confidence: {(1-prediction)*100:.1f}%")
