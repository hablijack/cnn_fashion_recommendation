import streamlit as st
import os
from PIL import Image
import numpy as np
import pickle
import tensorflow
from keras.applications.resnet50 import ResNet50, preprocess_input
from keras.layers import GlobalMaxPooling2D
import cv2
from numpy.linalg import norm
from sklearn.neighbors import NearestNeighbors
import requests
from io import BytesIO


# === CONFIG ===
PICKLE_PATH = "image_data.pkl"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# === LOAD IMAGE DATA ===
with open(PICKLE_PATH, "rb") as f:
    image_data = pickle.load(f)

identifiers = list(image_data.keys())
feature_list = np.array([image_data[k]["feature"] for k in identifiers])


# === INITIALIZE MODEL ===
base_model = ResNet50(weights='imagenet', include_top=False,
                      input_shape=(224, 224, 3))
base_model.trainable = False
model = tensorflow.keras.Sequential([
    base_model,
    GlobalMaxPooling2D()
])


# === HELPER FUNCTIONS ===
def save_uploaded_file(uploaded_file):
    """Save the uploaded file to a temporary folder."""
    file_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def extract_feature(img_path, model):
    """Extract normalized feature vector from an uploaded image."""
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    img = np.array(img)
    expand_img = np.expand_dims(img, axis=0)
    pre_image = preprocess_input(expand_img)
    result = model.predict(pre_image, verbose=0).flatten()
    normalized = result / norm(result)
    return normalized


def recommend(features, feature_list, n_neighbors=6):
    """Find the nearest neighbors based on cosine or Euclidean distance."""
    neighbors = NearestNeighbors(
        n_neighbors=n_neighbors, algorithm='brute', metric='euclidean')
    neighbors.fit(feature_list)
    distance, indices = neighbors.kneighbors([features])
    return indices


def load_image_from_url(url):
    """Load image from URL and return as PIL Image."""
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return Image.open(BytesIO(response.content))
    except Exception as e:
        st.warning(f"Could not load image from {url}: {e}")
        return None


# === STREAMLIT UI ===
st.title("🧥 Fashion Recommendation System")
st.write("Upload an image to find visually similar products.")

uploaded_file = st.file_uploader(
    "Upload an image file", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_path = save_uploaded_file(uploaded_file)

    st.subheader("Uploaded Image")
    uploaded_image = Image.open(uploaded_file)
    st.image(uploaded_image, caption="Your Uploaded Image", width=250)

    # Extract feature for uploaded image
    features = extract_feature(file_path, model)

    # Get recommendations
    indices = recommend(features, feature_list)

    st.subheader("Similar Products")
    cols = st.columns(5)

    for i, col in enumerate(cols):
        if i < len(indices[0]):
            rec_id = identifiers[indices[0][i]]
            rec_entry = image_data[rec_id]

            img_url = rec_entry["url"]
            name = rec_entry["name"]

            rec_img = load_image_from_url(img_url)
            if rec_img is not None:
                with col:
                    st.image(rec_img, caption=name, width=150)
                    st.markdown(
                        f"[View Image]({img_url})", unsafe_allow_html=True)
