import streamlit as st
import numpy as np
import librosa
import joblib
import sounddevice as sd
import soundfile as sf
import tempfile
import os
import noisereduce as nr
from scipy.signal import butter, lfilter
import pandas as pd
import altair as alt

# -------------------- PARAMETERS --------------------
SR = 44100
DUR = 3.0
N_MFCC = 13
MODEL_PATH = "pest_model.pkl"
DATASET_FOLDER = "audio_data_augmented"

# Pest images (make sure these exist)
PEST_IMAGES = {
    "beetle": "images/beetle.jpg",
    "locust": "images/locust.jpg",
    "rat": "images/rat.jpg",
    "non_pest": "images/non_pest.jpg"
}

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

# -------------------- UTILS --------------------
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

def extract_mfcc_from_array(y, sr=SR, n_mfcc=N_MFCC):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0).reshape(1, -1)

def display_pest_image(pest_name):
    img_path = PEST_IMAGES.get(pest_name)
    if img_path and os.path.exists(img_path):
        st.image(img_path, caption=pest_name.capitalize(), width=350)  # uniform size
    else:
        st.warning(f"No image available for '{pest_name}'.")

def plot_probabilities(proba):
    df = pd.DataFrame({
        "Pest": class_names,
        "Probability (%)": [p * 100 for p in proba]
    })
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Pest", sort=None),
            y="Probability (%)",
            color=alt.Color("Pest", legend=None)
        )
        .properties(width=400, height=300)
    )
    st.altair_chart(chart, use_container_width=True)

# -------------------- STYLING --------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #5BBA6F, #3FA34D, #054A29, #137547, #2A9134);
        color: white;
    }
    h1, h2, h3 {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- APP UI --------------------
st.title("🎧 Pest Sound Detection System")
st.write("Detect pests via microphone recording or audio upload with noise reduction and bandpass filtering.")

# Navigation tabs
tab = st.radio("Select Detection Mode:", ["🎤 Live Detection", "📂 Upload File"])

# -------------------- LIVE DETECTION --------------------
if tab == "🎤 Live Detection":
    duration = st.slider("Recording duration (seconds)", 1, 6, 3)
    if st.button("🔴 Record & Detect"):
        try:
            rec = sd.rec(int(duration * SR), samplerate=SR, channels=1, dtype='float32')
            sd.wait()
            rec = rec.flatten()

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            sf.write(tmp.name, rec, SR)

            y_proc = preprocess_audio(tmp.name)
            feat = extract_mfcc_from_array(y_proc, sr=SR)
            proba = model.predict_proba(feat)[0]
            pred = int(model.predict(feat)[0])
            predicted_name = class_names[pred]
            confidence = float(np.max(proba) * 100)

            st.success(f"Prediction: **{predicted_name}** ({confidence:.1f}% confidence)")
            st.info(f"Recommendation: {pesticide_suggestions.get(predicted_name, 'No suggestion available.')}")

            display_pest_image(predicted_name)
            plot_probabilities(proba)

        except Exception as e:
            st.error(f"Error: {e}")

# -------------------- FILE UPLOAD --------------------
elif tab == "📂 Upload File":
    uploaded = st.file_uploader("Upload Pest Audio (.wav)", type=["wav"])
    if uploaded is not None:
        try:
            up_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            up_tmp.write(uploaded.read())
            up_tmp.flush()

            y_proc = preprocess_audio(up_tmp.name)
            feat = extract_mfcc_from_array(y_proc, sr=SR)
            proba = model.predict_proba(feat)[0]
            pred = int(model.predict(feat)[0])
            predicted_name = class_names[pred]
            confidence = float(np.max(proba) * 100)

            st.success(f"Prediction: **{predicted_name}** ({confidence:.1f}% confidence)")
            st.info(f"Recommendation: {pesticide_suggestions.get(predicted_name, 'No suggestion available.')}")

            display_pest_image(predicted_name)
            plot_probabilities(proba)

        except Exception as e:
            st.error(f"Error: {e}")

