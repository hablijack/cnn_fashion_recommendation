# 🧥 Fashion Recommendation System
> A deep learning–based image similarity engine for fashion product recommendations.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

My first steps in learning and training a neural-network... so be gentle with my attempt :-P 

<div>
  <img src="docs/screenshot1.png" alt="Demo Screenshot" width="300">
  <img src="docs/screenshot2.png" alt="Demo Screenshot" width="300">
</div>


---

## 📘 Overview

This project implements a **visual similarity search engine** that recommends fashion products based on an uploaded image.  
It leverages **ResNet50** (pretrained on ImageNet) to extract high-dimensional feature vectors and **Nearest Neighbors** search for similarity matching.

I wanted to create a fashion recommendation based on an image that you provide. So basically give it an image and get similar looking products.

The system consists of three core components:

1. **Image Webserver** – serves fashion product images.  
2. **Model Training** – extracts and stores image embeddings.  
3. **Web UI** – interactive Streamlit interface for searching visually similar items.

But how to get a huge amount of sample-data to play with? 
Luckily there is: kaggle.com

With this datasets you have everything you need to play with and experiment!

---

## 📂 Project Structure

```
.
├── training.py           # Feature extraction and pickle generation
├── webui.py              # Streamlit-based web interface
├── mock_imageserver/     # Mock server hosting product images
├── products.csv          # Product metadata (uuid, imageUrl, productName)
├── image_data.pkl        # Serialized embeddings (output)
├── requirements.txt
└── README.md
```

---

## 🧠 Dataset

Uses the [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) dataset from Kaggle.

After downloading, extract the images to:
```
mock_imageserver/raw_images/
```

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/fashion-recommendation.git
cd fashion-recommendation
```

### 2. Create a Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🖼️ Image Webserver

Let's say you have an imageserver providing all your product-images... This is simulated by my ./mock_imageserver/
Start the mock image API to serve product images locally.

```bash
python3 server.py
```

Access example images at:
```
http://localhost:3000/images/1163.jpg
```

---

## 🧩 Model Training

Generate image embeddings and store them as a serialized dataset.

```bash
python3 training.py
```

**Process:**
- Reads `products.csv` (`uuid`, `imageUrl`, `productName`)
- Downloads missing images
- Extracts 2048-dimensional normalized feature vectors using **ResNet50 + GlobalMaxPooling2D**
- Stores results in `image_data.pkl`

---

## 🌐 Web Interface

Launch the Streamlit-based similarity search app.
What it does is the same vectorization with the ResNet50 + GlobalMaxPooling2D of the uploaded image and then finding the most equal image out of our pickl vectors -> It utilizes the "NearestNeighbors" algorithm.

The rest is boilerplate code to display 5 of the most equal findings in a webpage. 

```bash
streamlit run webui.py
```

**Features:**
- Upload any `.jpg`, `.jpeg`, or `.png` image  
- Feature extraction using the same ResNet50 pipeline  
- Finds top visually similar products via **Euclidean distance**  
- Displays image results and product metadata directly in the UI  

---

## 🧰 Technologies

| Category | Tools / Frameworks |
|-----------|--------------------|
| Deep Learning | TensorFlow, Keras (ResNet50) |
| Image Processing | OpenCV, NumPy |
| Similarity Search | scikit-learn (NearestNeighbors) |
| Web Interface | Streamlit |
| Data Handling | Pickle, Requests, CSV |

---

## 🧾 Notes

- The model is **feature-extraction only**; no fine-tuning performed.  
- Extend `products.csv` with additional metadata for richer recommendations.  
- Embedding files (`image_data.pkl`) can be reused across sessions.  

---

## Links

All my tests are based on "borrow" from these sources. I just utilized it differently:

- There is a nice medium article about this topic: https://medium.com/@farikrahman222/fashion-recommendation-system-with-machine-learning-f6f3a9105371
- And of course kaggle.com has a looot of notebooks: https://www.kaggle.com/code?searchQuery=fashion+recommendation
- And this github repo helped a lot: https://github.com/Fariqf/Fashion-Recommendations-
