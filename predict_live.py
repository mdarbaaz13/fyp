import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import os
import sys

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import SPEECH_STABILITY_FRAMES, SPEECH_CONFIDENCE_THRESHOLD, MODEL_PATH, ENCODER_PATH
from utils import load_model, normalize_landmarks

def main():
    try:
        model, encoder = load_model(MODEL_PATH, ENCODER_PATH)
        print("Model and LabelEncoder loaded successfully.")
    except Exception as e:
        print("Failed to load model files. Did you run train_model.py?")
        sys.exit(1)
        
    try:
        engine = pyttsx3.init()
    except Exception as e:
        print(f"Warning: pyttsx3 failed to init ({e}). TTS disabled.")
        engine = None
    
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    mp_draw = mp.solutions.drawing_utils
    
    # Open Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam. Please ensure it is connected and available.")
        sys.exit(1)
        
    stable_counter = 0
    last_prediction = None
    
    print("Starting live prediction. Press 'q' to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab webcam frame.")
            break
            
        # Flip frame horizontally for a mirror effect
        frame = cv2.flip(frame, 1)
        # Convert BGR to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            # Draw landmarks on screen
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            try:
                # Extract and normalize
                features = normalize_landmarks(hand_landmarks.landmark)
                # Reshape for scikit-learn (1 sample, 42 features)
                features_array = np.array(features).reshape(1, -1)
                
                # Predict probability
                proba = model.predict_proba(features_array)[0]
                max_prob_idx = np.argmax(proba)
                max_prob = proba[max_prob_idx]
                
                if max_prob >= SPEECH_CONFIDENCE_THRESHOLD:
                    predicted_label = encoder.inverse_transform([max_prob_idx])[0]
                    
                    # Speech stability logic
                    if predicted_label == last_prediction:
                        stable_counter += 1
                        if stable_counter == SPEECH_STABILITY_FRAMES:
                            if engine:
                                engine.say(predicted_label)
                                engine.runAndWait()
                            stable_counter = 0 # reset after speaking
                    else:
                        last_prediction = predicted_label
                        stable_counter = 1
                        
                    # Display Text
                    text = f"{predicted_label} ({max_prob*100:.1f}%)"
                    cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                else:
                    cv2.putText(frame, "Uncertain", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2, cv2.LINE_AA)
                    stable_counter = 0
                    
            except Exception as e:
                # Catch normalization or prediction errors without crashing
                print(f"Error during prediction: {e}")
                
        else:
            cv2.putText(frame, "No hand detected", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
            stable_counter = 0
            
        cv2.imshow("SignSense Live", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
