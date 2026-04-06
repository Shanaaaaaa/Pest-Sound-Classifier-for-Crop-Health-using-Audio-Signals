import numpy as np

features = np.load("features.npy")
labels = np.load("labels.npy")

print("Feature shape:", features.shape)
print("Labels shape:", labels.shape)
print("Labels:", labels)
