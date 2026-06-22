import os
import json
import numpy as np
from datasets import load_dataset

def generate_tiny_imagenet_stratified_splits(seed=42):
    print(f"Generating deterministic stratified splits of Tiny ImageNet (Seed: {seed})...")
    np.random.seed(seed)
    
    print("Loading Hugging Face dataset to map classes...")
    dataset = load_dataset("Maysee/tiny-imagenet")
    train_labels = np.array(dataset['train']['label'])
    
    num_classes = 200
    class_indices = {c: np.where(train_labels == c)[0] for c in range(num_classes)}
    
    for c in range(num_classes):
        np.random.shuffle(class_indices[c])
    
    master_indices = []
    max_images_per_class = max(len(np.where(train_labels == c)[0]) for c in range(num_classes))
    
    # Interleave one image from each class iteratively
    # This ensures that any prefix of size N (where N % num_classes == 0) is perfectly stratified
    for i in range(max_images_per_class):
        class_order = np.random.permutation(num_classes)
        for c in class_order:
            if i < len(class_indices[c]):
                master_indices.append(int(class_indices[c][i]))
                
    script_dir = os.path.dirname(os.path.abspath(__file__))
    filename = os.path.join(script_dir, "tiny_imagenet_shuffled_indices.json")
    with open(filename, "w") as f:
        json.dump(master_indices, f)
        
    print(f"Saved {len(master_indices)} master stratified indices to {filename}")

if __name__ == "__main__":
    print("--- Stratified Split Generation ---\n")

    generate_tiny_imagenet_stratified_splits(seed=42)
    
    print("All splits generated successfully.\n")