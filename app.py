# app.py

import streamlit as st
from PIL import Image
import numpy as np
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity
from feature_extractor import FeatureExtractor # Import our class

# --- Page Configuration ---
st.set_page_config(
    page_title="Visual Product Matcher",
    page_icon="👕",
    layout="wide"
)

# --- Functions ---
@st.cache_resource
def load_feature_extractor():
    """Loads the feature extractor model."""
    return FeatureExtractor()

@st.cache_data
def load_data():
    """Loads the pre-computed features and image paths."""
    features_path = 'features.pkl'
    paths_path = 'image_paths.pkl'
    if not os.path.exists(features_path) or not os.path.exists(paths_path):
        st.error("Feature files not found! Please run `feature_extractor.py` first.")
        st.stop()
    with open(features_path, 'rb') as f:
        all_features = pickle.load(f)
    with open(paths_path, 'rb') as f:
        image_paths = pickle.load(f)
    return all_features, image_paths

def save_uploaded_file(uploaded_file):
    """Saves the uploaded file to a temporary directory."""
    try:
        static_dir = 'static'
        if not os.path.exists(static_dir):
            os.makedirs(static_dir)
        file_path = os.path.join(static_dir, uploaded_file.name)
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        return file_path
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

# --- Main App ---
st.title("👕 Visual Product Matcher")
st.write("Upload an image of a product and we'll find similar items from our database.")

# Load resources
fe = load_feature_extractor()
all_features, image_paths = load_data()

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save and display uploaded image
    query_image_path = save_uploaded_file(uploaded_file)
    if query_image_path:
        query_image = Image.open(query_image_path)
        
        col1, col2 = st.columns([1, 3])
        with col1:
            st.subheader("Your Query Image")
            st.image(query_image, use_column_width=True)

        # Extract features from the query image
        query_features = fe.extract(query_image)

        # Calculate similarities
        similarities = cosine_similarity([query_features], all_features)[0]
        
        # Get top 5 matches
        top_n = 5
        top_indices = np.argsort(similarities)[-top_n:][::-1]

        with col2:
            st.subheader("Top Matches")
            
            # Display results in columns
            result_cols = st.columns(top_n)
            for i, idx in enumerate(top_indices):
                with result_cols[i]:
                    st.image(image_paths[idx], caption=f"Match: {similarities[idx]:.2%}")