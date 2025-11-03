#!/usr/bin/env python3
# coding: utf-8

import os
import csv
import requests
from tqdm import tqdm
import pickle
import cv2
import numpy as np
from numpy.linalg import norm
import tensorflow
from keras.applications.resnet50 import ResNet50, preprocess_input
from keras.layers import GlobalMaxPooling2D


# === CONFIG ===
CSV_PATH = "/home/christoph/Workspace/similar_products/products.csv"
DOWNLOAD_PATH = "/home/christoph/Workspace/similar_products/downloaded_images"
OUTPUT_PICKLE = "image_data.pkl"

os.makedirs(DOWNLOAD_PATH, exist_ok=True)


def initialize_model():
    """Initialize ResNet50 (imagenet pretrained) + GlobalMaxPooling2D."""
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    model = tensorflow.keras.Sequential([
        base_model,
        GlobalMaxPooling2D()
    ])
    return model


def extract_feature(img_path, model):
    """Extract normalized feature vector from an image using pretrained CNN."""
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Could not read image at {img_path}")
    img = cv2.resize(img, (224, 224))
    img = np.array(img)
    expand_img = np.expand_dims(img, axis=0)
    pre_image = preprocess_input(expand_img)
    result = model.predict(pre_image, verbose=0).flatten()
    normalized = result / norm(result)
    return normalized


def download_image(url, save_path):
    """Download image from URL and save locally."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(response.content)
        return True
    except Exception as e:
        print(f"❌ Failed to download {url}: {e}")
        return False


if __name__ == "__main__":
    model = initialize_model()
    image_data = {}

    print(f"📂 Reading CSV from: {CSV_PATH}")

    # Open the CSV file (semicolon-delimited)
    with open(CSV_PATH, newline='', encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile, delimiter=';')
        
        for row in tqdm(reader, desc="Processing products"):
            uuid = row["uuid"].strip()
            image_url = row["imageUrl"].strip()
            product_name = row["productName"].strip()

            # Build local download path
            filename = f"{uuid}.jpg"
            img_path = os.path.join(DOWNLOAD_PATH, filename)

            # Download image if not already downloaded
            if not os.path.exists(img_path):
                success = download_image(image_url, img_path)
                if not success:
                    continue  # Skip this product if download fails

            # Extract feature vector
            try:
                feature_vector = extract_feature(img_path, model)
            except Exception as e:
                print(f"⚠️ Could not process {uuid}: {e}")
                continue

            # Store structured data
            image_data[uuid] = {
                "identifier": uuid,
                "name": product_name,
                "url": image_url,
                "feature": feature_vector
            }

    # Save everything into one pickle file
    with open(OUTPUT_PICKLE, "wb") as f:
        pickle.dump(image_data, f)

    print(f"\n✅ Saved {len(image_data)} entries to {OUTPUT_PICKLE}")
