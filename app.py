
import os
import urllib.request

import streamlit as st
import numpy as np
import cv2
import joblib

from PIL import Image
from skimage.feature import hog


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Living and Non-Living Classifier",
    page_icon="🌱",
    layout="centered"
)


# --------------------------------------------------
# MODEL FILE CONFIGURATION
# --------------------------------------------------

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "Living_NonLiving_Final_Model.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "Living_NonLiving_Final_Scaler.pkl"
)

MODEL_URL = (
    "https://github.com/Priyanka170306/"
    "Living-NonLiving-ML-Classifier/releases/download/"
    "v1.0.0/Living_NonLiving_Final_Model.pkl"
)

SCALER_URL = (
    "https://github.com/Priyanka170306/"
    "Living-NonLiving-ML-Classifier/releases/download/"
    "v1.0.0/Living_NonLiving_Final_Scaler.pkl"
)


# --------------------------------------------------
# DOWNLOAD MODEL FILES
# --------------------------------------------------

def download_if_missing(url, destination):

    if not os.path.exists(destination):

        urllib.request.urlretrieve(
            url,
            destination
        )


# --------------------------------------------------
# LOAD TRAINED MODEL AND SCALER
# --------------------------------------------------

@st.cache_resource
def load_models():

    download_if_missing(
        MODEL_URL,
        MODEL_PATH
    )

    download_if_missing(
        SCALER_URL,
        SCALER_PATH
    )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


try:

    with st.spinner("Loading trained ML model..."):

        model, scaler = load_models()

except Exception as e:

    st.error(
        "Unable to load the trained model. "
        "Please try again later."
    )

    st.exception(e)
    st.stop()


# --------------------------------------------------
# IMAGE FEATURE EXTRACTION
# --------------------------------------------------

def extract_image_features(image):

    image = cv2.resize(
        image,
        (32, 32)
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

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
            [image],
            [channel],
            None,
            [8],
            [0, 256]
        )

        cv2.normalize(
            histogram,
            histogram
        )

        color_features.extend(
            histogram.flatten()
        )

    features = np.concatenate(
        [hog_features, color_features]
    )

    return features.reshape(1, -1)


# --------------------------------------------------
# APPLICATION INTERFACE
# --------------------------------------------------

st.title(
    "🌱 Living and Non-Living Things Classifier"
)

st.write(
    "Upload an image to classify it as Living "
    "or Non-Living using a Machine Learning model."
)

st.divider()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button(
        "Classify Image",
        type="primary"
    ):

        with st.spinner("Analyzing image..."):

            image_array = np.array(image)

            features = extract_image_features(
                image_array
            )

            scaled_features = scaler.transform(
                features
            )

            prediction = model.predict(
                scaled_features
            )[0]

        if prediction == 1:

            st.success(
                "Prediction: LIVING 🌱"
            )

        else:

            st.success(
                "Prediction: NON-LIVING 🚗"
            )


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("About the Model")

st.write(
    "This project uses a K-Nearest Neighbors (KNN) "
    "classifier with HOG features and RGB color histograms."
)

st.write(
    "**Test Accuracy:** 88.35%"
)

st.write(
    "**Test F1 Score:** 90.66%"
)

st.info(
    "Limitation: The model was trained on selected "
    "CIFAR-10 animal and vehicle categories. It may "
    "not reliably classify plants, humans, buildings, "
    "furniture, or other unseen categories."
)

st.caption(
    "Machine Learning based image classification "
    "using HOG features, color histograms and KNN."
)
