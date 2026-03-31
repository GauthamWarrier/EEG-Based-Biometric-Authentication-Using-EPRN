import numpy as np
import os
import sys

# Define configuration directly to ensure it matches the actual dataset parameters used during training
NUM_SUBJECTS = 16
SAMPLE_PER_FILE = 5000
INPUT_LENGTH = 66
INPUT_CHANNELS = 5
DATA_FOLDER = './processed_features'
OUTPUT_FILE = './model/normalization.npz'

def compute_normalization():
    print("Loading EEG data to compute global normalization parameters...")
    
    all_data = []
    
    # Load all files just like dataset.py does
    for subj in range(1, NUM_SUBJECTS + 1):
        for sess in range(1, 4):
            path = f"{DATA_FOLDER}/{subj}_{sess}_features.npz"
            if os.path.exists(path):
                data = np.load(path)
                features = data['features'] if 'features' in data else data[list(data.keys())[0]]
                
                # Take first samples per file
                n_samples = min(SAMPLE_PER_FILE, len(features))
                for i in range(n_samples):
                    if features[i].shape == (INPUT_LENGTH, INPUT_CHANNELS):
                        all_data.append(features[i])
                        
    if not all_data:
        print("No valid data found in processed_features/")
        sys.exit(1)
        
    all_data_np = np.array(all_data, dtype=np.float32)
    print(f"Loaded {len(all_data_np)} valid samples.")
    
    # Compute global mean and std
    global_mean = all_data_np.mean()
    global_std = all_data_np.std()
    
    print(f"Computed Global Mean: {global_mean}")
    print(f"Computed Global Std:  {global_std}")
    
    # Save to file
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    np.savez(OUTPUT_FILE, mean=global_mean, std=global_std)
    print(f"Saved normalization parameters to {OUTPUT_FILE}")

if __name__ == '__main__':
    compute_normalization()
