import streamlit as st
import numpy as np
import librosa
import librosa.display
import joblib
import sounddevice as sd
import soundfile as sf
import tempfile
import os
import noisereduce as nr
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter

# ---------------- Parameters ----------------
SR = 44100
DUR = 3.0
N_MFCC = 13
MODEL_PATH = "pest_model.pkl"
DATASET_FOLDER = "audio_data_augmented"

# Load model
model = joblib.load(MODEL_PATH)
class_names = sorted([f for f in os.listdir(DATASET_FOLDER) if os.path.isdir(os.path.join(DATASET_FOLDER, f))])

# Pesticide suggestions
pesticide_suggestions = {
    "beetle": "Neem oil or Carbaryl (follow label & local regulations).",
    "locust": "Malathion or eco-friendly locust control measures.",
    "rat": "Use rodent traps and follow safe rodenticide practice.",
    "non_pest": "No pesticide needed."
}

# Pest images (optional)
pest_images = {
    "beetle": "https://upload.wikimedia.org/wikipedia/commons/1/1d/Coleoptera_collage.png",
    "locust": "https://upload.wikimedia.org/wikipedia/commons/1/1a/Locust_2.jpg",
    "rat": "https://upload.wikimedia.org/wikipedia/commons/0/0b/Rattus_norvegicus_1.jpg",
    "non_pest": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/72/Check_green_icon.svg/1200px-Check_green_icon.svg.png"
}

# ---------------- Utility Functions ----------------
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=300, highcut=8000, fs=SR):
    b, a = butter_bandpass(lowcut, highcut, fs, order=4)
    return lfilter(b, a, data)

def load_and_fix(path, sr=SR, dur=DUR):
    y, _ = librosa.load(path, sr=sr, duration=dur)
    expected_len = int(sr * dur)
    if len(y) < expected_len:
        y = np.pad(y, (0, expected_len - len(y)), mode='constant')
    else:
        y = y[:expected_len]
    return y

def preprocess_audio(path):
    y = load_and_fix(path, sr=SR, dur=DUR)
    try:
        y = nr.reduce_noise(y=y, sr=SR)
    except:
        pass
    y = bandpass_filter(y, lowcut=300, highcut=8000, fs=SR)
    y = y / (np.max(np.abs(y)) + 1e-9)
    return y

def extract_mfcc(y, sr=SR, n_mfcc=N_MFCC):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0).reshape(1, -1)

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Pest Sound Detector", page_icon="🎧", layout="wide")

# Custom CSS
st.markdown("""
<style>
    body {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 12px 24px;
        border-radius: 8px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎧 Pest Sound Detector")
st.markdown("### Upload or record a pest sound, and get detection results with pesticide suggestions.")

col1, col2 = st.columns(2)

# -------- Record Live Audio --------
with col1:
    st.subheader("🎤 Record Live Audio")
    duration = st.slider("Recording Duration (seconds)", 1, 6, 3)
    if st.button("🔴 Start Recording"):
        st.info("Recording... Please make the pest sound near the mic.")
        rec = sd.rec(int(duration * SR), samplerate=SR, channels=1, dtype='float32')
        sd.wait()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        sf.write(tmp.name, rec, SR)

        y_proc = preprocess_audio(tmp.name)
        feat = extract_mfcc(y_proc)
        proba = model.predict_proba(feat)[0]
        pred = int(model.predict(feat)[0])
        predicted_name = class_names[pred]

        st.image(pest_images[predicted_name], width=200)
        st.success(f"Detected Pest: **{predicted_name}**")
        st.info(f"💡 Suggested Action: {pesticide_suggestions[predicted_name]}")
        st.bar_chart({class_names[i]: proba[i] for i in range(len(class_names))})
        st.audio(tmp.name, format="audio/wav")

# -------- Upload File --------
with col2:
    st.subheader("📂 Upload Audio File")
    uploaded = st.file_uploader("Upload a .wav file", type=["wav"])
    if uploaded:
        up_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        up_tmp.write(uploaded.read())
        y_proc = preprocess_audio(up_tmp.name)
        feat = extract_mfcc(y_proc)
        proba = model.predict_proba(feat)[0]
        pred = int(model.predict(feat)[0])
        predicted_name = class_names[pred]

        st.image(pest_images[predicted_name], width=200)
        st.success(f"Detected Pest: **{predicted_name}**")
        st.info(f"💡 Suggested Action: {pesticide_suggestions[predicted_name]}")
        st.bar_chart({class_names[i]: proba[i] for i in range(len(class_names))})
        st.audio(up_tmp.name, format="audio/wav")
