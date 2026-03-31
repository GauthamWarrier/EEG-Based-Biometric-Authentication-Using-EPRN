import torch
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from model.eprn_model import RobustEPRN

def calc_sim(emb1, emb2):
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)

def test_fixed_embeddings():
    print("Loading model and normalization stats...")
    model = RobustEPRN(config.NUM_SUBJECTS, config.NUM_EMOTIONS)
    model_path = './results/best_eprn_robust_model.pth'
    norm_path = './model/normalization.npz'
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    norm_data = np.load(norm_path)
    global_mean = float(norm_data['mean'])
    global_std = float(norm_data['std'])
    print(f"Loaded Global Mean: {global_mean:.4f}, Std: {global_std:.4f}")

    files = [f for f in os.listdir('./processed_features') if f.endswith('.npz')]
    if not files:
        print("No real test data found.")
        return
        
    embeddings = {}
    with torch.no_grad():
        for file in files[:6]: # Test first 6 files
            path = os.path.join('./processed_features', file)
            data = np.load(path)
            features = data['features'] if 'features' in data else data[list(data.keys())[0]]
            
            # Take up to 50 samples
            n_samples = min(50, len(features))
            sample = features[0:n_samples]
            
            # Global normalization
            sample = (sample - global_mean) / (global_std + 1e-8)
            
            tensor_data = torch.FloatTensor(sample)
            
            subject_logits, emotion_logits, rectified_features = model(tensor_data)
            
            # Fixed embedding logic
            probs = torch.softmax(subject_logits, dim=1)
            embedding = probs.mean(dim=0).numpy().tolist()
            embeddings[file] = embedding
            
    with open('fixed_sim_results.txt', 'w', encoding='utf-8') as f:
        f.write("Cosine similarities with Fixed Logic:\n")
        keys = list(embeddings.keys())
        for i in range(len(keys)):
            for j in range(i+1, len(keys)):
                sim = calc_sim(embeddings[keys[i]], embeddings[keys[j]])
                f.write(f"{keys[i]} vs {keys[j]}: {sim:.4f}\n")
    print("Done. Results saved to fixed_sim_results.txt")

if __name__ == '__main__':
    test_fixed_embeddings()
