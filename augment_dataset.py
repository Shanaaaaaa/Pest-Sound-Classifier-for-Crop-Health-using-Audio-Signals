import os
import librosa
import soundfile as sf
import numpy as np

input_dir = "audio_data"  # Your dataset folder
output_dir = "audio_data_augmented"  # Output folder

os.makedirs(output_dir, exist_ok=True)

sr = 22050  # Sampling rate

def add_noise(y, noise_factor=0.005):
    noise = np.random.randn(len(y))
    return y + noise_factor * noise

def shift_sound(y, shift_max=2, shift_direction='both'):
    shift = np.random.randint(sr * shift_max)
    if shift_direction == 'right':
        shift = -shift
    elif shift_direction == 'both':
        if np.random.randint(0, 2):
            shift = -shift
    return np.roll(y, shift)

def speed_change(y, speed_factor):
    # Resample method (compatible with new librosa)
    return librosa.resample(y, orig_sr=sr, target_sr=int(sr * speed_factor))

for class_name in os.listdir(input_dir):
    class_path = os.path.join(input_dir, class_name)
    output_class_path = os.path.join(output_dir, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    for filename in os.listdir(class_path):
        if filename.endswith(".wav"):
            filepath = os.path.join(class_path, filename)
            y, _ = librosa.load(filepath, sr=sr)

            # Save original
            sf.write(os.path.join(output_class_path, filename), y, sr)

            # Noise
            sf.write(os.path.join(output_class_path, filename.replace(".wav", "_noise.wav")),
                     add_noise(y), sr)

            # Shift
            sf.write(os.path.join(output_class_path, filename.replace(".wav", "_shift.wav")),
                     shift_sound(y), sr)

            # Speed change
            sf.write(os.path.join(output_class_path, filename.replace(".wav", "_speed.wav")),
                     speed_change(y, 1.1), sr)

print("✅ Dataset augmentation complete!")
