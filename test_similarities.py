import torch
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from model.eprn_model import RobustEPRN

def calc_sim(emb1, emb2):
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)

def test_embeddings():
    print("Loading model...")
    model = RobustEPRN(config.NUM_SUBJECTS, config.NUM_EMOTIONS)
    model_path = './results/best_eprn_robust_model.pth'
    if not os.path.exists(model_path):
        print(f"Model path {model_path} does not exist.")
        return
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Generate dummy data for two different users
    # In reality, the issue happens with real data. We can try random data first,
    # or look for real test data in processed_features or test_data
    
    files = os.listdir('./processed_features')
    if not files:
        print("No real test data found.")
        return
        
    print(f"Found {len(files)} files. Testing...")
    embeddings_rect = {}
    embeddings_logits = {}
    embeddings_probs = {}
    with torch.no_grad():
        for file in files[:5]: # just test a few
            path = os.path.join('./processed_features', file)
            data = np.load(path)
            if 'features' in data:
                features = data['features']
            else:
                first_key = list(data.keys())[0]
                features = data[first_key]
                
            sample = features[0:1].reshape(1, 66, 5)
            sample = (sample - sample.mean()) / (sample.std() + 1e-8)
            tensor_data = torch.FloatTensor(sample)
            
            subject_logits, emotion_logits, rectified_features = model(tensor_data)
            
            embeddings_rect[file] = rectified_features.mean(dim=0).numpy()
            embeddings_logits[file] = subject_logits.mean(dim=0).numpy()
            probs = torch.softmax(subject_logits, dim=1)
            embeddings_probs[file] = probs.mean(dim=0).numpy()
            
    with open('sim_results.txt', 'w', encoding='utf-8') as f:
        keys = list(embeddings_rect.keys())
        
        f.write("=== Model Predictions (File-level Normalization) ===\n")
        with torch.no_grad():
            for file in keys:
                path = os.path.join('./processed_features', file)
                data = np.load(path)
                features = data['features'] if 'features' in data else data[list(data.keys())[0]]
                
                # File-level normalization
                features_norm = (features - features.mean()) / (features.std() + 1e-8)
                
                preds = []
                for i in range(10):
                    sample = features_norm[i:i+1].reshape(1, 66, 5)
                    tensor_data = torch.FloatTensor(sample)
                    logits, _, _ = model(tensor_data)
                    pred = torch.argmax(logits, dim=1).item()
                    preds.append(pred)
                f.write(f"{file}: First 10 preds: {preds}\n")
                
    print("Done. Results saved to sim_results.txt")

if __name__ == '__main__':
    test_embeddings()
