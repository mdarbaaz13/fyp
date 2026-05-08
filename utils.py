import pickle
import os

def normalize_landmarks(landmarks):
    """
    Normalizes 21 hand landmarks relative to the wrist (landmark 0).
    Ignores z-coordinate as per project constraints.
    
    Args:
        landmarks: A list of objects with .x and .y attributes (e.g., MediaPipe landmarks, or objects with x and y fields).
        
    Returns:
        A flat list of 42 floats representing (x0, y0, ..., x20, y20) normalized.
    """
    # Landmark 0 is the wrist
    wrist_x = landmarks[0].x
    wrist_y = landmarks[0].y

    normalized = []
    for lm in landmarks:
        norm_x = lm.x - wrist_x
        norm_y = lm.y - wrist_y
        normalized.extend([norm_x, norm_y])
        
    return normalized

def load_model(model_path, encoder_path):
    """
    Loads the trained Random Forest model and LabelEncoder from disk.
    
    Args:
        model_path (str): Path to the sign_model.pkl file
        encoder_path (str): Path to the label_encoder.pkl file
        
    Returns:
        model: Loaded sklearn Random Forest classifier
        encoder: Loaded sklearn LabelEncoder
    """
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Model or encoder not found. Ensure {model_path} and {encoder_path} exist.")
        
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        with open(encoder_path, 'rb') as f:
            encoder = pickle.load(f)
            
        return model, encoder
    except Exception as e:
        print(f"Error loading model files: {e}")
        raise
