
import streamlit as st
import numpy as np
import librosa
import pickle
import tempfile
import sounddevice as sd
from scipy.io.wavfile import write
from recommend_pesticide import get_pesticide_recommendation

# Load trained model
with open("pest_model.pkl", "rb") as f:
    model = pickle.load(f)

# Class label names
class_names = ["Non-Pest", "Beetle", "Locust"]

st.title("🌿 Pest Sound Classifier (Mic & File Upload)")
st.markdown("Upload a `.wav` file or record using your microphone to detect pests based on sound.")

# Method selector
method = st.radio("Choose Input Method:", ["📁 Upload .wav file", "🎙️ Record via Microphone"])

def predict(filepath):
    y, sr = librosa.load(filepath, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)
    prediction = model.predict(mfcc_mean)[0]
    probas = model.predict_proba(mfcc_mean)[0]
    confidence = np.max(probas) * 100
    class_name = class_names[prediction]
    pesticide = get_pesticide_recommendation(prediction)

    st.subheader(f"🎧 Detected Class: {class_name}")
    st.write(f"🔍 Confidence: **{confidence:.2f}%**")
    st.info(f"💊 Pesticide Suggestion: {pesticide}")

# Upload
if method == "📁 Upload .wav file":
    uploaded_file = st.file_uploader("Upload Audio", type=["wav"])
    if uploaded_file:
        st.audio(uploaded_file, format="audio/wav")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file.read())
            predict(tmp.name)

# Microphone
elif method == "🎙️ Record via Microphone":
    if st.button("Start Recording"):
        fs = 44100
        duration = 5
        st.warning("Recording 5 seconds... make sound or play pest sound nearby.")
        audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            write(tmp.name, fs, audio)
            predict(tmp.name)
