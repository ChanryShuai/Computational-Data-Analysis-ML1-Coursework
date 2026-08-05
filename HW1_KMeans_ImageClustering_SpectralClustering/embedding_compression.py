import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt

# Load AImodel.npy
embeddings = np.load('AImodel.npy')
print( embeddings.shape, embeddings.dtype) 


# Calculate memory usage in megabytes
def calculate_memory_mb(data_shape, bytes_per_element):
    # 1024 * 1024 from bytes -> KB -> MB
    return np.prod(data_shape) * bytes_per_element / (1024 * 1024)

# Calculate cosine similarity with equation defined in the problem prompt:
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# 1. Data Preparation
# Normalize the embeddings 
normalized_em = normalize(embeddings)

# k = 256
# Try different k values
k_values = [64, 128, 256, 512]
compression_ratios = []
reconstruction_qualities = []

print("\nAnalyzing different k values:")
for k in k_values:
    print(f"\nWith k = {k}:")
    # K-means clustering
    kmeans = KMeans(n_clusters=k, random_state=42)
    cluster_indices = kmeans.fit_predict(normalized_em)
    centroids = kmeans.cluster_centers_
     
    # Original memory (float32 = 4 bytes)
    original_memory_mb = calculate_memory_mb(embeddings.shape, 4)
    # After compression memory
    centroids_memory_mb = calculate_memory_mb(centroids.shape, 4)
    indices_memory_mb = calculate_memory_mb(cluster_indices.shape, 1)
    compressed_memory_mb = centroids_memory_mb + indices_memory_mb

    # compression ratio
    compression_ratio = original_memory_mb / compressed_memory_mb
    compression_ratios.append(compression_ratio)
    
#  2. reconstruction quality
    mapped_centroids = centroids[cluster_indices]
    similarities = []

    # Calculate average cosine similarity with equation defined in the problem prompt:
    for a, b in zip(normalized_em, mapped_centroids):
        similarity = cosine_similarity(a, b)
        similarities.append(similarity)
    avg_cosine_similarity = np.mean(similarities)
    reconstruction_qualities.append(avg_cosine_similarity)
    
    print(f"Original memory: {original_memory_mb:.4f} MB")
    print(f"Compressed memory: {compressed_memory_mb:.4f} MB")
    print(f"Compression ratio: {compression_ratio:.2f}x")
    print(f"Average Cosine Similarity: {avg_cosine_similarity:.4f}")


#  Compression Ratio vs K Plot
plt.figure(figsize=(8, 6))
plt.plot(k_values, compression_ratios, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Compression Ratio')
plt.title('Compression Ratio vs. K') 
plt.savefig('compression_ratio.png')
plt.close()

#  Reconstruction Quality vs K Plot
plt.figure(figsize=(8, 6))
plt.plot(k_values, reconstruction_qualities, 'ro-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Avg Cosine Similarity')
plt.title('Reconstruction Quality vs. K') 
plt.savefig('reconstruction_quality.png')
plt.close()
