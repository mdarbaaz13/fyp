import os
import pandas as pd
import numpy as np
import csv
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import RAW_DATA_PATH, CSV_PATH, SELECTED_CLASSES
from utils import normalize_landmarks

class SimpleLandmark:
    """Helper class to match MediaPipe landmark structure for normalize_landmarks"""
    def __init__(self, x, y):
        self.x = x
        self.y = y

def main():
    train_csv_path = os.path.join(RAW_DATA_PATH, "train.csv")
    if not os.path.exists(train_csv_path):
        print(f"Error: train.csv not found at {train_csv_path}")
        print("Please ensure the Kaggle dataset is placed in dataset/raw/")
        return

    try:
        df_train = pd.read_csv(train_csv_path)
    except Exception as e:
        print(f"Error reading train.csv: {e}")
        return
        
    # Use all classes in the dataset
    df_filtered = df_train
    
    total_processed = 0
    total_skipped = 0
    rows_saved = 0
    
    # Prepare CSV file output directory and header
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    header = []
    for i in range(21):
        header.extend([f"x{i}", f"y{i}"])
    header.append("label")
    
    print(f"Starting extraction for {len(df_filtered)} samples...")
    try:
        with open(CSV_PATH, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            
            for index, row in df_filtered.iterrows():
                total_processed += 1
                
                # dataset train.csv typically contains 'path' column
                if 'path' in row:
                    parquet_rel_path = row['path']
                else:
                    parquet_rel_path = f"train_landmark_files/{row['participant_id']}/{row['sequence_id']}.parquet"
                    
                parquet_path = os.path.join(RAW_DATA_PATH, parquet_rel_path)
                
                if not os.path.exists(parquet_path):
                    print(f"Skipping {parquet_rel_path} - File not found")
                    total_skipped += 1
                    continue
                    
                try:
                    pq_df = pd.read_parquet(parquet_path)
                    
                    # check for right hand first, fallback to left hand
                    rh_df = pq_df[pq_df['type'] == 'right_hand'].dropna(subset=['x', 'y'])
                    lh_df = pq_df[pq_df['type'] == 'left_hand'].dropna(subset=['x', 'y'])
                    
                    if not rh_df.empty:
                        target_df = rh_df
                    elif not lh_df.empty:
                        target_df = lh_df
                    else:
                        # Silently skip as per requirements (or log occasionally)
                        total_skipped += 1
                        continue
                        
                    frames = target_df['frame'].unique()
                    if len(frames) == 0:
                        total_skipped += 1
                        continue
                        
                    # Find middle frame
                    median_frame = int(np.median(frames))
                    
                    if median_frame not in frames:
                        # find closest frame if exact median is missing
                        median_frame = frames[np.argmin(np.abs(frames - median_frame))]
                        
                    frame_data = target_df[target_df['frame'] == median_frame]
                    
                    # Sort by landmark_index to ensure (0, 1, 2, ... 20)
                    frame_data = frame_data.sort_values('landmark_index')
                    
                    if len(frame_data) != 21:
                        total_skipped += 1
                        continue
                        
                    # Create landmark objects with .x and .y
                    landmarks = [SimpleLandmark(r['x'], r['y']) for _, r in frame_data.iterrows()]
                    
                    # Normalize landmarks (wrist relative)
                    normalized_features = normalize_landmarks(landmarks)
                    
                    # Append row to CSV
                    csv_row = normalized_features + [row['sign']]
                    writer.writerow(csv_row)
                    rows_saved += 1
                    
                except Exception as e:
                    print(f"Error processing {parquet_rel_path}: {e}")
                    total_skipped += 1
                    
    except Exception as e:
        print(f"Error opening CSV path {CSV_PATH} for writing: {e}")
        
    print("\n--- Extraction Summary ---")
    print(f"Total processed: {total_processed}")
    print(f"Total skipped: {total_skipped}")
    print(f"Rows saved: {rows_saved}")

if __name__ == "__main__":
    main()
