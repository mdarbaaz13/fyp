import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(BASE_DIR, "dataset", "raw")
CSV_PATH = os.path.join(BASE_DIR, "dataset", "landmarks.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, "models", "confusion_matrix.png")

SPEECH_STABILITY_FRAMES = 5
SPEECH_CONFIDENCE_THRESHOLD = 0.45

SELECTED_CLASSES = [
    "hello", "yes", "no", "brother", "drink", "shoe",
    "who", "up", "tree", "thankyou", "please", "quiet", "food",
    "airplane", "dance", "make", "potty", "shower"
]
