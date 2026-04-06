# app_live_noise_robust.py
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
from scipy.signal import butter, lfilter
import matplotlib.pyplot as plt

# ---------- Parameters (keep same as training) ----------
SR = 44100            # sample rate used in training
DUR = 3.0             # fixed duration (seconds)
N_MFCC = 13           # MFCC count (must match training)
MODEL_PATH = "pest_model.pkl"
DATASET_FOLDER = "audio_data_augmented"  # used to infer class names
# -------------------------------------------------------

# Load model
model = joblib.load(MODEL_PATH)

# Get class names dynamically (folder order must match label encoding used in extraction)
class_names = sorted([f for f in os.listdir(DATASET_FOLDER) if os.path.isdir(os.path.join(DATASET_FOLDER, f))])

# Pesticide suggestions map (adjust as needed)
pesticide_suggestions = {
    "beetle": "Neem oil or Carbaryl (follow label & local regulations).",
    "locust": "Malathion or eco-friendly locust control measures.",
    "rat": "Use rodent traps and follow safe rodenticide practice.",
    "non_pest": "No pesticide needed."
}

st.title("🎧 Live Pest Sound Detector — Noise-robust")
st.write("Record audio (via mic) while playing a sound (e.g., YouTube). App captures, denoises, predicts and suggests pesticide.")

# ---------- Utility functions ----------
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=300, highcut=8000, fs=SR):
    # pest insect sounds often lie in mid/high frequency; adjust if needed
    b, a = butter_bandpass(lowcut, highcut, fs, order=4)
    y = lfilter(b, a, data)
    return y

def load_and_fix(path, sr=SR, dur=DUR):
    y, _ = librosa.load(path, sr=sr, duration=dur)
    expected_len = int(sr * dur)
    if len(y) < expected_len:
        y = np.pad(y, (0, expected_len - len(y)), mode='constant')
    else:
        y = y[:expected_len]
    return y

def preprocess_audio(path):
    # load & fix length
    y = load_and_fix(path, sr=SR, dur=DUR)
    # noise reduction (simple spectral gating)
    try:
        y = nr.reduce_noise(y=y, sr=SR)
    except Exception:
        # fallback if noisereduce fails
        pass
    # bandpass to remove very low and very high noise
    y = bandpass_filter(y, lowcut=300, highcut=8000, fs=SR)
    # normalize
    maxv = np.max(np.abs(y)) + 1e-9
    y = y / maxv
    return y

def extract_mfcc_from_array(y, sr=SR, n_mfcc=N_MFCC):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    feat = np.mean(mfcc.T, axis=0).reshape(1, -1)
    return feat

# ---------- UI Controls ----------
st.sidebar.header("Recording settings")
duration = st.sidebar.slider("Recording duration (seconds)", min_value=1, max_value=6, value=3)
lowcut = st.sidebar.slider("Bandpass lowcut (Hz)", min_value=50, max_value=1000, value=300)
highcut = st.sidebar.slider("Bandpass highcut (Hz)", min_value=2000, max_value=15000, value=8000)
st.sidebar.markdown("Tips: Move microphone close to the speaker. Use moderate volume. Avoid feedback loops (use headphones if needed).")

st.write("---")
col1, col2 = st.columns([1,1])

with col1:
    if st.button("🔴 Record & Detect (live)"):
        st.info("Recording... play the pest audio (e.g., from YouTube) near your mic now.")
        try:
            fs = SR
            rec = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
            sd.wait()
            rec = rec.flatten()
        except Exception as e:
            st.error(f"Recording failed: {e}")
            rec = None

        if rec is not None:
            # save temp
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            sf.write(tmp.name, rec, SR)
            # preprocess
            y_proc = preprocess_audio(tmp.name)
            # save processed preview (optional)
            proc_tmp = tmp.name.replace(".wav", "_proc.wav")
            sf.write(proc_tmp, y_proc, SR)
            # show audio players
            st.write("Raw recorded audio:")
            st.audio(tmp.name, format="audio/wav")
            st.write("Processed audio (denoised + filtered):")
            st.audio(proc_tmp, format="audio/wav")

            # Extract and predict
            feat = extract_mfcc_from_array(y_proc, sr=SR)
            proba = model.predict_proba(feat)[0]
            pred = int(model.predict(feat)[0])
            confidence = float(np.max(proba) * 100)
            predicted_name = class_names[pred] if pred < len(class_names) else str(pred)

            st.success(f"Prediction: **{predicted_name}** ({confidence:.1f}% confidence)")
            suggestion = pesticide_suggestions.get(predicted_name, "No suggestion available.")
            st.info(f"Recommended action: {suggestion}")

            # show probability per class
            probs_display = {class_names[i]: float(proba[i]*100) for i in range(len(class_names))}
            st.write("Class probabilities (%)")
            st.write(probs_display)
# plot spectrogram for debug
            fig, ax = plt.subplots(figsize=(6, 3))
            S = librosa.feature.melspectrogram(y=y_proc, sr=SR)
            S_db = librosa.power_to_db(S, ref=np.max)
            import librosa.display
            img = librosa.display.specshow(S_db, sr=SR, x_axis='time', y_axis='mel', ax=ax)
            ax.set_title("Processed Mel spectrogram")
            st.pyplot(fig)

            # cleanup
            try:
                os.remove(tmp.name)
                os.remove(proc_tmp)
            except Exception:
                pass

with col2:
    st.write("Or upload a WAV file to test (use same format as training):")
    uploaded = st.file_uploader("Upload .wav", type=["wav"])
    if uploaded is not None:
        # save temp file
        up_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        up_tmp.write(uploaded.read()); up_tmp.flush()
        # preprocess and predict
        y_proc = preprocess_audio(up_tmp.name)
        proc_tmp = up_tmp.name.replace(".wav", "_proc.wav")
        sf.write(proc_tmp, y_proc, SR)
        st.write("Processed audio preview:")
        st.audio(proc_tmp, format="audio/wav")

        feat = extract_mfcc_from_array(y_proc, sr=SR)
        proba = model.predict_proba(feat)[0]
        pred = int(model.predict(feat)[0])
        confidence = float(np.max(proba) * 100)
        predicted_name = class_names[pred] if pred < len(class_names) else str(pred)

        st.success(f"Prediction: **{predicted_name}** ({confidence:.1f}% confidence)")
        st.info(f"Recommended action: {pesticide_suggestions.get(predicted_name, 'No suggestion available.')}")

        # cleanup temp files
        try:
            os.remove(up_tmp.name)
            os.remove(proc_tmp)
        except Exception:
            pass

st.write("---")
st.caption("If mic recordings still fail: increase playback volume, move mic closer to speaker, or try headphone microphone (closer, less echo).")
