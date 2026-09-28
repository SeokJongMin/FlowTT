import numpy as np
import sys
import os
import argparse

def generate_zipf_data(num_samples, num_features, vocab_size, alpha, output_file):
    print(f"Generating Zipfian data with alpha={alpha}...")
    # Generate Zipfian distribution for each feature
    # Using np.random.zipf can be slow for large sizes, but we'll limit to small size
    X_cat = np.zeros((num_samples, num_features), dtype=np.int32)
    for f in range(num_features):
        # Generate samples from zipf
        samples = np.random.zipf(alpha, num_samples)
        # Cap the values to vocab_size and shift to 0-indexed
        samples = np.clip(samples - 1, 0, vocab_size - 1)
        X_cat[:, f] = samples

    # Dense features (dummy)
    X_int = np.random.randn(num_samples, 13).astype(np.float32)
    # Labels (dummy)
    y = np.random.randint(0, 2, size=(num_samples,)).astype(np.float32)
    # Counts
    counts = np.array([vocab_size] * num_features, dtype=np.int32)

    np.savez(output_file, X_cat=X_cat, X_int=X_int, y=y, counts=counts)
    print(f"Saved {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--alpha', type=float, default=1.5)
    parser.add_argument('--output', type=str, default='/data/sjm/zipf_processed.npz')
    args = parser.parse_args()
    
    generate_zipf_data(100000, 20, 32768, args.alpha, args.output)
