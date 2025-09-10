# feature_extractor.py
#pip install tensorflow numpy opencv-python pillow scikit-lear

import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model
import numpy as np
import os
from PIL import Image
import pickle

class FeatureExtractor:
    def __init__(self):
        # Use ResNet50 pre-trained on ImageNet
        base_model = ResNet50(weights='imagenet')
        # We'll use the output of the layer before the final classification layer
        self.model = Model(inputs=base_model.input, outputs=base_model.get_layer('avg_pool').output)

    def extract(self, img):
        """
        Extracts a deep feature vector from an image.
        :param img: PIL.Image object
        :return: A 2048-dimensional feature vector
        """
        img = img.resize((224, 224)).convert('RGB')  # ResNet50 input size
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        features = self.model.predict(x, verbose=0)[0] # Set verbose to 0 to prevent printing
        # Normalize the features
        features = features / np.linalg.norm(features)
        return features

if __name__ == '__main__':
    fe = FeatureExtractor()
    
    database_path = 'database'
    image_paths = []
    
    # Ensure database path exists
    if not os.path.exists(database_path):
        print(f"Error: The directory '{database_path}' does not exist. Please create it and add images.")
    else:
        for img_name in sorted(os.listdir(database_path)):
            if img_name.endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(database_path, img_name))

        all_features = []
        for img_path in image_paths:
            print(f"Extracting features from: {img_path}")
            try:
                img = Image.open(img_path)
                feature = fe.extract(img)
                all_features.append(feature)
            except Exception as e:
                print(f"Could not process {img_path}: {e}")
                continue

        # Save the features and image paths
        with open('features.pkl', 'wb') as f:
            pickle.dump(all_features, f)
        
        with open('image_paths.pkl', 'wb') as f:
            pickle.dump(image_paths, f)

        print("All features extracted and saved successfully.")