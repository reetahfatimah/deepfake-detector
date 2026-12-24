import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras import layers, models

def build_cbam_model(input_shape=(64, 64, 3)):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D()(layers.BatchNormalization()(x))
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(layers.BatchNormalization()(x))
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(layers.BatchNormalization()(x))

    # CBAM - Channel Attention
    c = x.shape[-1]
    a = layers.GlobalAveragePooling2D()(x)
    b = layers.GlobalMaxPooling2D()(x)
    d1 = layers.Dense(max(c // 16, 1), activation='relu')
    d2 = layers.Dense(c)
    ch = layers.Activation('sigmoid')(layers.Add()([d2(d1(a)), d2(d1(b))]))
    x = layers.multiply([x, layers.Reshape((1, 1, c))(ch)])

    # CBAM - Spatial Attention
    avg = layers.Lambda(lambda t: tf.reduce_mean(t, -1, keepdims=True))(x)
    mx  = layers.Lambda(lambda t: tf.reduce_max(t, -1, keepdims=True))(x)
    sp  = layers.Conv2D(1, 7, padding='same', activation='sigmoid')(
        layers.Concatenate()([avg, mx]))
    x = layers.multiply([x, sp])

    x = layers.GlobalAveragePooling2D()(layers.Dropout(0.5)(x))
    x = layers.Dense(128, activation='relu')(layers.Dropout(0.3)(layers.Dense(128, activation='relu')(x)))
    outputs = layers.Dense(1, activation='sigmoid')(x)

    return models.Model(inputs, outputs)

@st.cache_resource
def load_model():
    model = build_cbam_model()
    model.load_weights("deepfake_cbam_model.h5")
    return model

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
