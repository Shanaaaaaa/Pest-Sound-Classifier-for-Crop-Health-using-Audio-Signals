import streamlit as st
import numpy as np
import librosa
import joblib
import os

# Load trained model
model = joblib.load("pest_model.pkl")

# Get class names from dataset structure
base_path = "audio_data_augmented"
class_names = sorted([f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))])

st.title("🐞 Pest Sound Classifier (Multi-Class)")
st.write("Upload an audio file (.wav) or record sound to detect pests.")

# Feature extraction
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc.T, axis=0)
    return mfcc_mean.reshape(1, -1)

# File upload
uploaded_file = st.file_uploader("Upload a .wav file", type=["wav"])

if uploaded_file is not None:
    # Save temp file
    temp_path = "temp.wav"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    # Extract features & predict
    features = extract_features(temp_path)
    prediction = model.predict(features)[0]
    predicted_class = class_names[prediction]

    st.success(f"✅ Predicted: **{predicted_class}**")
