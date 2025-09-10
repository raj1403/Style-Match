# Style-Match
# Visual Product Matcher

## Description
This project is a content-based image retrieval system. It takes a user-uploaded product image as a query and returns the most visually similar products from a catalog. This is achieved by converting images into high-dimensional feature vectors using a pre-trained deep learning model (ResNet50) and then calculating the cosine similarity between the query vector and the vectors of all images in the database.

## Features
-   Upload an image (JPG, PNG, JPEG).
-   Displays the top 5 most similar products.
-   Shows the similarity score for each match.
-   Simple, clean web interface built with Streamlit.

## Technology Stack
-   **Backend:** Python
-   **Deep Learning:** TensorFlow, Keras (ResNet50)
-   **Image Processing:** OpenCV, Pillow
-   **Core Libraries:** NumPy, scikit-learn
-   **Web Framework:** Streamlit

## Setup and Installation

1.  **Clone the repository or download the files.**

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Create and populate the database:**
    -   Create a folder named `database`.
    -   Add your product images to the `database` folder.

## How to Run

1.  **Index the database images:**
    -   Run the feature extractor script once to process all images in the `database` folder.
    ```bash
    python feature_extractor.py
    ```
    -   This will create `features.pkl` and `image_paths.pkl`.

2.  **Launch the web application:**
    ```bash
    streamlit run app.py
    ```
    -   Your browser will open at `http://localhost:8501`.
