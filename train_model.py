import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import CSV_PATH, MODEL_PATH, ENCODER_PATH, CONFUSION_MATRIX_PATH, SELECTED_CLASSES

def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found. Please run src/extract_landmarks.py first.")
        return
        
    try:
        print(f"Loading data from {CSV_PATH}...")
        df = pd.read_csv(CSV_PATH)
    except Exception as e:
        print(f"Error reading {CSV_PATH}: {e}")
        return
        
    if df.empty:
        print(f"Error: {CSV_PATH} is empty. No data to train on.")
        return
        
    df = df[df['label'].isin(SELECTED_CLASSES)]
    if df.empty:
        print(f"Error: No data found for the selected classes: {SELECTED_CLASSES}")
        return

        
    # Split features and labels
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Encode string labels to integers
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    # Train-test split (80/20 stratified)
    print("Splitting dataset into 80% train and 20% test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )
    
    # Train model
    print("Training RandomForestClassifier(n_estimators=100)...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train.values, y_train)
    
    # Predict and evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- Evaluation Metrics ---")
    print(f"Accuracy Score: {accuracy * 100:.2f}%\n")
    
    target_names = encoder.classes_
    print("Full Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    
    fig, ax = plt.subplots(figsize=(12, 12))
    disp.plot(ax=ax, cmap=plt.cm.Blues, xticks_rotation='vertical')
    
    os.makedirs(os.path.dirname(CONFUSION_MATRIX_PATH), exist_ok=True)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    print(f"Saved confusion matrix visualization to {CONFUSION_MATRIX_PATH}")
    
    # Save model and encoder
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    try:
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(clf, f)
        with open(ENCODER_PATH, 'wb') as f:
            pickle.dump(encoder, f)
        print(f"Saved trained Random Forest model to {MODEL_PATH}")
        print(f"Saved fitted LabelEncoder to {ENCODER_PATH}")
    except Exception as e:
        print(f"Error saving model files: {e}")

if __name__ == "__main__":
    main()
