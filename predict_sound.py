
import numpy as np
import librosa
import pickle
from recommend_pesticide import get_pesticide_recommendation

# Load model
with open("pest_model.pkl", "rb") as f:
    model = pickle.load(f)

def predict_audio(file_path):
    try:
        y, sr = librosa.load(file_path, sr=None)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)
        prediction = model.predict(mfcc_mean)[0]

        if prediction == 1:
            print("❌ Pest sound detected!")
            print("Recommended pesticide:", get_pesticide_recommendation("general"))
        else:
            print("✅ No pest sound detected.")
    except Exception as e:
        print("Error:", e)

# Example: Uncomment below line to test
predict_audio("audio_data/pest/beetle.wav")

