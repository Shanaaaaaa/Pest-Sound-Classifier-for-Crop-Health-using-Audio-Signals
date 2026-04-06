
import os
import numpy as np
import librosa

DATASET_PATH = "audio_data"
FEATURES_PATH = "features.npy"
LABELS_PATH = "labels.npy"

def extract_features(directory, label):
    features = []
    labels = []
    for filename in os.listdir(directory):
        if filename.endswith(".wav"):
            filepath = os.path.join(directory, filename)
            try:
                y, sr = librosa.load(filepath, sr=None)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
                mfcc_mean = np.mean(mfcc.T, axis=0)
                features.append(mfcc_mean)
                labels.append(label)
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
    return features, labels

def main():
    all_features = []
    all_labels = []

    pest_dir = os.path.join(DATASET_PATH, "pest")
    non_pest_dir = os.path.join(DATASET_PATH, "non_pest")

    pest_features, pest_labels = extract_features(pest_dir, 1)
    non_pest_features, non_pest_labels = extract_features(non_pest_dir, 0)

    all_features.extend(pest_features)
    all_features.extend(non_pest_features)
    all_labels.extend(pest_labels)
    all_labels.extend(non_pest_labels)

    np.save(FEATURES_PATH, np.array(all_features))
    np.save(LABELS_PATH, np.array(all_labels))

    print(f"Saved {len(all_features)} feature vectors and labels.")

if __name__ == "__main__":
    main()
