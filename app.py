import streamlit as st
import numpy as np
import cv2
from PIL import Image

# ----------------------------------------
# Backend Functions
# ----------------------------------------

def load_image(file):
    image = Image.open(file).convert('L')  # grayscale
    return np.array(image)

def add_noise(image):
    noisy = image.copy()
    prob = 0.02

    salt = np.random.rand(*image.shape) < prob
    noisy[salt] = 255

    pepper = np.random.rand(*image.shape) < prob
    noisy[pepper] = 0

    return noisy

def denoise(image):
    return cv2.GaussianBlur(image, (5, 5), 0)

def svd_compress(image, k):
    img = np.float32(image)

    U, S, VT = np.linalg.svd(img, full_matrices=False)

    S_k = np.diag(S[:k])
    U_k = U[:, :k]
    VT_k = VT[:k, :]

    compressed = np.dot(U_k, np.dot(S_k, VT_k))

    return np.clip(compressed, 0, 255).astype(np.uint8)

# ----------------------------------------
# Streamlit UI
# ----------------------------------------

st.set_page_config(page_title="SVD Image Compression", layout="wide")

st.title("🖼️ Image Compression using SVD + Noise Filtering")

st.markdown("Upload an image, add noise, filter it, and compress using SVD.")

# File uploader
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load image
    original = load_image(uploaded_file)

    st.subheader("Original Image")
    st.image(original, clamp=True)

    # Slider for k
    k = st.slider("Select k (compression level)", min_value=5, max_value=200, value=50)

    # Process button
    if st.button("Run Compression"):
        # Step 1: Add noise
        noisy = add_noise(original)

        # Step 2: Denoise
        denoised = denoise(noisy)

        # Step 3: Compress
        compressed = svd_compress(original, k)

        # Display results in columns
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Noisy Image")
            st.image(noisy, clamp=True)

        with col2:
            st.subheader("Denoised Image")
            st.image(denoised, clamp=True)

        with col3:
            st.subheader(f"Compressed Image (k={k})")
            st.image(compressed, clamp=True)

        # Optional: download button
        st.download_button(
            label="Download Compressed Image",
            data=cv2.imencode('.png', compressed)[1].tobytes(),
            file_name="compressed.png",
            mime="image/png"
        )