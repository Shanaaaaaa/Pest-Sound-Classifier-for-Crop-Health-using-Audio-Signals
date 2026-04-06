import os
import numpy as np
import librosa

# Updated class label mapping
class_labels = {
    "non_pest": 0,
    "beetle": 1,
    "locust": 2,
    "rat": 3
}

def extract_features(directory, label):
    features = []
    labels = []
    for filename in os.listdir(directory):
        if filename.endswith(".wav"):
            file_path = os.path.join(directory, filename)
            y, sr = librosa.load(file_path, sr=None)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc.T, axis=0)
            features.append(mfcc_mean)
            labels.append(label)
    return features, labels

def main():
    all_features = []
    all_labels = []

    for class_name, label in class_labels.items():
        folder_path = os.path.join("audio_data", class_name)
        if os.path.exists(folder_path):
            ftrs, lbls = extract_features(folder_path, label)
            all_features.extend(ftrs)
            all_labels._
