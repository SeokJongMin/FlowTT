import numpy as np
import sys

def analyze_prefix_sharing(npz_file, tt_p_shapes):
    print(f"Analyzing {npz_file} with TT shapes {tt_p_shapes}")
    data = np.load(npz_file)
    X_cat = data['X_cat']
    print(f"X_cat shape: {X_cat.shape}")
    
    unique_indices, counts = np.unique(X_cat, return_counts=True)
    print(f"Total indices: {X_cat.size}, Unique indices: {len(unique_indices)}")
    
    exact_reuse_ratio = (X_cat.size - len(unique_indices)) / X_cat.size
    print(f"Exact Deduplication Reuse Ratio: {exact_reuse_ratio:.4f}")
    
    M = X_cat.max() + 1
    p = int(np.ceil(M ** (1/3.0)))
    p1 = p2 = p
    p3 = int(np.ceil(M / (p1 * p2)))
    print(f"Estimated TT core shapes for max index {M}: {p1}, {p2}, {p3}")
    
    prefixes = unique_indices % (p1 * p2)
    
    unique_prefixes, prefix_counts = np.unique(prefixes, return_counts=True)
    print(f"Unique Prefixes: {len(unique_prefixes)}")
    
    print(f"Average Prefix Group Size: {len(unique_indices) / len(unique_prefixes):.2f}")
    print(f"Max Prefix Group Size: {prefix_counts.max()}")
    
    prefix_reuse_ratio = (X_cat.size - len(unique_prefixes)) / X_cat.size
    print(f"Prefix-Based Reuse Ratio: {prefix_reuse_ratio:.4f}")
    
    print("-" * 50)

if __name__ == "__main__":
    analyze_prefix_sharing('/data/sjm/avazu_processed.npz', [32, 32, 32])
    analyze_prefix_sharing('/data/sjm/aliccp_processed.npz', [32, 32, 32])
