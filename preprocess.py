import cv2

IMG_SIZE = 128

def load_and_preprocess_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Invalid Image Path")

    # Resize image
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Noise Reduction
    image = cv2.GaussianBlur(image, (5, 5), 0)

    # Normalize
    image = image / 255.0

    return image