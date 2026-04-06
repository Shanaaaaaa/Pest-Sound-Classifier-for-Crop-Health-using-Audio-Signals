import streamlit as st
import numpy as np
import librosa
import pickle
import sounddevice as sd
from scipy.io.wavfile import write
from recommend_pesticide import get_pesticide_recommendation
import tempfile
import os

st.title("🎙️ Live Audio Pest Detection (Mic Mode)")

# Load model
with open("pest_model.pkl", "rb") as f:
    model = pickle.load(f)

# Record audio
st.write("Click below to record 5 seconds of audio from your microphone.")

if st.button("🎤 Record and Analyze"):
    fs = 44100
    duration = 5
    st.info("Recording... please stay quiet or play pest sound.")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        write(tmp_file.name, fs, recording)
        tmp_filepath = tmp_file.name

    try:
        y, sr = librosa.load(tmp_filepath, sr=None)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)
        prediction = model.predict(mfcc_mean)[0]

        if prediction == 1:
            st.error("❌ Pest sound detected from mic input!")
            pesticide = get_pesticide_recommendation("general")
            st.warning(f"🧴 Recommended Pesticide: **{pesticide}**")
        else:
            st.success("✅ No pest sound detected.")
    except Exception as e:
        st.error(f"Error processing mic audio: {e}")
