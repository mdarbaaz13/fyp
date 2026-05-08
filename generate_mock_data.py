import os
import pandas as pd
import numpy as np

def generate_mock_data():
    raw_dir = "/home/srujan/Desktop/1NT23IS065/signsense/dataset/raw"
    os.makedirs(raw_dir, exist_ok=True)
    
    classes = ["hello", "thanks", "yes", "no"]
    data = []
    
    # Create mock sequences
    for participant_id in [0, 1]:
        part_dir = os.path.join(raw_dir, "train_landmark_files", str(participant_id))
        os.makedirs(part_dir, exist_ok=True)
        
        for c in classes:
            for i in range(5):
                seq_id = hash(f"{participant_id}_{c}_{i}") % 1000000
                rel_path = f"train_landmark_files/{participant_id}/{seq_id}.parquet"
                abs_path = os.path.join(raw_dir, rel_path)
                
                # Generate a dataframe for a parquet file
                # frame, row_id, type, landmark_index, x, y, z
                rows = []
                frame = 10
                for lm in range(21):
                    # add some slight pattern based on class to ensure model learns something
                    offset = classes.index(c) * 0.1
                    x = np.random.rand() * 0.5 + offset
                    y = np.random.rand() * 0.5 + offset
                    rows.append({
                        'frame': frame,
                        'row_id': f"{frame}-right_hand-{lm}",
                        'type': 'right_hand',
                        'landmark_index': lm,
                        'x': x,
                        'y': y,
                        'z': 0.0
                    })
                
                df_pq = pd.DataFrame(rows)
                df_pq.to_parquet(abs_path)
                
                data.append({
                    'path': rel_path,
                    'participant_id': participant_id,
                    'sequence_id': seq_id,
                    'sign': c
                })
                
    df_train = pd.DataFrame(data)
    df_train.to_csv(os.path.join(raw_dir, "train.csv"), index=False)
    print("Mock dataset generated successfully.")

if __name__ == "__main__":
    generate_mock_data()
