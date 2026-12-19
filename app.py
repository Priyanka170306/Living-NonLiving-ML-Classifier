
import streamlit as st
import numpy as np
import cv2
import joblib
import os

from PIL import Image
from skimage.feature import hog

st.set_page_config(
    page_title="Living and Non-Living Classifier",
    page_icon="🌱",
    layout="centered"
)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    model = joblib.load(
        os.path.join(MODEL_DIR, "Living_NonLiving_Final_Model.pkl")
    )
    scaler = joblib.load(
        os.path.join(MODEL_DIR, "Living_NonLiving_Final_Scaler.pkl")
    )
    return model, scaler

model, scaler = load_models()

def extract_image_features(image):
    image = cv2.resize(image, (32, 32))

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    color_features = []

    for channel in range(3):
        histogram = cv2.calcHist(
            [image], [channel], None, [8], [0, 256]
        )
        cv2.normalize(histogram, histogram)
        color_features.extend(histogram.flatten())

    features = np.concatenate([
        hog_features,
        color_features
    ])

    return features.reshape(1, -1)

st.title("🌱 Living and Non-Living Things Classifier")

st.write(
    "Upload an image to classify it as Living or Non-Living "
    "using a Machine Learning model."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify Image"):
        with st.spinner("Analyzing image..."):
            image_array = np.array(image)

            features = extract_image_features(image_array)
            scaled_features = scaler.transform(features)

            prediction = model.predict(scaled_features)[0]

        if prediction == 1:
            st.success("Prediction: LIVING 🌱")
        else:
            st.success("Prediction: NON-LIVING 🚗")

st.divider()

st.caption(
    "Machine Learning based image classification using "
    "HOG features, color histograms and K-Nearest Neighbors."
)
