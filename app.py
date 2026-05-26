from flask import Flask, render_template, request
import os
import joblib
import numpy as np

from preprocess import load_and_preprocess_image
from feature_extraction import extract_features
from risk_engine import calculate_risk

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load trained model
model = joblib.load('models/skin_cancer_model.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    if 'image' not in request.files:
        return 'No file uploaded'

    file = request.files['image']

    if file.filename == '':
        return 'No selected file'

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Preprocess
    image = load_and_preprocess_image(filepath)

    # Feature Extraction
    features = extract_features(image)
    features = features.reshape(1, -1)

    # Prediction
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    confidence = np.max(probability)

    if prediction == 1:
        result = 'Malignant'
    else:
        result = 'Benign'

    risk_level = calculate_risk(confidence, result)

    return render_template(
        'index.html',
        prediction=result,
        confidence=round(confidence * 100, 2),
        risk=risk_level,
        image_path=filepath
    )


if __name__ == '__main__':
    app.run(debug=True)