import cv2
import numpy as np

def extract_features(image):

    # Convert image to uint8
    img = (image * 255).astype(np.uint8)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Histogram Features
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # Edge Features
    edges = cv2.Canny(gray, 100, 200)
    edge_feature = np.mean(edges)

    # Combine Features
    features = np.hstack([hist, edge_feature])

    return features