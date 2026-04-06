import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import os

# Load features and labels
X = np.load("features.npy")
y = np.load("labels.npy")

# Get class names from folder structure
base_path = "audio_data_augmented"
folders = sorted([f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))])
class_names = folders  # Matches label encoding

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # ensure all classes in train & test
)

# Train model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)

# Classification report (specify labels to avoid mismatch)
print("📊 Classification Report:")
print(classification_report(
    y_test, y_pred,
    labels=np.arange(len(class_names)),  # ensures all classes included
    target_names=class_names,
    zero_division=0
))

# Save model
joblib.dump(clf, "pest_model.pkl")
print("✅ Multi-class model trained and saved as pest_model.pkl")
