import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from preprocess import load_and_preprocess_image
from feature_extraction import extract_features

DATASET_PATH = "dataset"

X = []
y = []

# BENIGN IMAGES
benign_path = os.path.join(DATASET_PATH, "benign")

for file in os.listdir(benign_path):

    path = os.path.join(benign_path, file)

    try:
        image = load_and_preprocess_image(path)
        features = extract_features(image)

        X.append(features)
        y.append(0)

    except:
        print("Error loading:", path)

# MALIGNANT IMAGES
malignant_path = os.path.join(DATASET_PATH, "malignant")

for file in os.listdir(malignant_path):

    path = os.path.join(malignant_path, file)

    try:
        image = load_and_preprocess_image(path)
        features = extract_features(image)

        X.append(features)
        y.append(1)

    except:
        print("Error loading:", path)

X = np.array(X)
y = np.array(y)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy * 100)

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Save Model
joblib.dump(model, "models/skin_cancer_model.pkl")

print("Model Saved Successfully")