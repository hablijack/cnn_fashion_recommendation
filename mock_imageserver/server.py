#!/usr/bin/env python3
# coding: utf-8

from flask import Flask, send_from_directory, abort
import os

# Configuration
IMAGE_FOLDER = "/home/christoph/Workspace/similar_products/mock_imageserver/raw_images"

app = Flask(__name__)

@app.route("/images/<path:filename>")
def serve_image(filename):
    """Serve images from the IMAGE_FOLDER directory."""
    try:
        return send_from_directory(IMAGE_FOLDER, filename)
    except FileNotFoundError:
        abort(404, description=f"Image {filename} not found.")


if __name__ == "__main__":
    # Enable HTTPS by using ssl_context if you have certs, otherwise use plain HTTP
    # Example: app.run(host="localhost", port=3000, ssl_context=('cert.pem', 'key.pem'))
    
    print("✅ Image server running at: http://localhost:3000/images/<filename>")
    app.run(host="0.0.0.0", port=3000, debug=True)
