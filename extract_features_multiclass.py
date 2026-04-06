import os
import numpy as np
import librosa
import noisereduce as nr
from scipy.signal import butter, lfilter

# ---------- Parameters ----------
SR = 44100     # Sample rate (same as in app)
DUR = 3.0      # Duration in seconds
N_MFCC = 13    # MFCC count

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=300, highcut=8000, fs=SR):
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
    y = load_and_fix(path, sr=SR, dur=DUR)
    try:
        y = nr.reduce_noise(y=y, sr=SR)
    except Exception:
        pass
    y = bandpass_filter(y, lowcut=300, highcut=8000, fs=SR)
    maxv = np.max(np.abs(y)) + 1e-9
    y = y / maxv
    return y

def extract_features(directory, label):
    features = []
    labels = []
    for filename in os.listdir(directory):
        if filename.endswith(".wav"):
            file_path = os.path.join(directory, filename)
            y = preprocess_audio(file_path)
            mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
            mfcc_mean = np.mean(mfcc.T, axis=0)
            features.append(mfcc_mean)
            labels.append(label)
    return features, labels

def main():
    base_path = "audio_data_augmented"
    class_folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]
    class_labels = {name: idx for idx, name in enumerate(sorted(class_folders))}
    print(f"📂 Detected classes: {class_labels}")

    all_features = []
    all_labels = []

    for class_name, label in class_labels.items():
        folder_path = os.path.join(base_path, class_name)
        ftrs, lbls = extract_features(folder_path, label)
        all_features.extend(ftrs)
        all_labels.extend(lbls)

    np.save("features.npy", np.array(all_features))
    np.save("labels.npy", np.array(all_labels))

    print(f"✅ Extracted {len(all_features)} samples across {len(class_labels)} classes.")

if __name__ == "__main__":
    main()
