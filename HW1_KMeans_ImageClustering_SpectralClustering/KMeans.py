from PIL import Image #pillow
import numpy as np
import time

class KMeansImpl:
    def __init__(self):
        """
        Initializes params to be needed for the clustering algorithm.
        """
        self.centroids = None
        self.labels = None
        self.compressed_image = None
        self.num_iterations = 0
        self.time_taken = 0.0

    def load_image(self, image_name="parrots.png"):
        """
        Returns the image as a NumPy array 
        """
        return np.array(Image.open(image_name))

    def compress(self, pixels, num_clusters, norm_distance=2):
        """
        Compress the image using K-Means clustering.

        Parameters:
            pixels: 3D image for each channel (a, b, 3), values range from 0 to 255.
            num_clusters: Number of clusters (k) to use for compression.
            norm_distance: Type of distance metric to use for clustering.
                            Can be 1 for Manhattan distance or 2 for Euclidean distance.
                            Default is 2 (Euclidean).

        Returns:
            Dictionary containing:
                "class": Cluster assignments for each pixel.
                "centroid": Locations of the cluster centroids.
                "img": Compressed image with each pixel assigned to its closest cluster.
                "number_of_iterations": total iterations taken by algorithm
                "time_taken": time taken by the compression algorithm
        """

        # start implementation timer
        start_time = time.time()
        
        # Get the original shape of the image
        original_shape = pixels.shape
        # Reshape the image to a 2D array where each row is a pixel (N_pixels, 3)
        pixels_2d = pixels.reshape(-1, 3).astype(np.float64)
        
        # Initialize centroids by randomly choosing 'k' unique pixels from the image
        np.random.seed(42)   
        initial_indices = np.random.choice(len(pixels_2d), num_clusters, replace=False)
        centroids = pixels_2d[initial_indices]
        
        # While k-means is guaranteed to converge, we will set a max iteration limit and a threshold for convergence, as the num of iterations to converge to a local minimum can be very high.
        iterations = 0
        max_iterations = 300
        threshold = 0.001 
        
        # run k-means clustering
        while iterations < max_iterations:
            old_centroids = centroids.copy()

            # Calcualtiong for either L1 or L2 norm distance
            if norm_distance == 2:
                # Calculate the squared Euclidean distance from each pixel to each centroid
                # using vectorized operation:
                # ||p - c||² = ||p||² - 2 * (p ⋅ c) + ||c||²
                distances = (
                    np.sum(pixels_2d**2, axis=1, keepdims=True) - 2 * np.dot(pixels_2d, centroids.T) +
                    np.sum(centroids**2, axis=1)
                )
            elif norm_distance == 1:
                # Calculate the L1 (Manhattan) distance:
                # Distance = |r1 - r2| + |g1 - g2| + |b1 - b2|
                # we'll be looping through centroids  
                distances = np.zeros((len(pixels_2d), num_clusters))
                for i in range(num_clusters):
                    distances[:, i] = np.sum(np.abs(pixels_2d - centroids[i]), axis=1)

            # Assignment step: argmin()
            assignments = np.argmin(distances, axis=1)
            
            # Update step: udpate centroids by calculating the mean of all pixels in each cluster
            new_centroids = np.zeros_like(centroids)
            for i in range(num_clusters):
                # get all points currently assigned to cluster i
                points_in_cluster = pixels_2d[assignments == i]
                if len(points_in_cluster) > 0:
                    # calculate the new centroid
                    new_centroids[i] = np.mean(points_in_cluster, axis=0)
                else:
                    # re-assigning a random pixel to emplty clusters
                    new_centroids[i] = pixels_2d[np.random.choice(len(pixels_2d))]

            centroids = new_centroids
            
            # Check for convergence using the threshold
            centroid_shift = np.sum((centroids - old_centroids) ** 2)
            if centroid_shift < threshold:
                break
            
            iterations += 1
        
        # Reconstruct the image 
        reconstructed_pixels = centroids[assignments]
        
        # Reshape the 2D pixel array back to 3D image format
        reconstructed_img = reconstructed_pixels.reshape(original_shape)
        
        # As defined in the problem, the range of values should be [0, 255] 
        reconstructed_img = np.clip(reconstructed_img, 0, 255).astype(np.uint8)
        
        # Update init variables 
        self.time_taken = time.time() - start_time
        self.centroids = centroids
        self.labels = assignments + 1  # Make labels 1-based as per requirements
        self.compressed_image = reconstructed_img
        self.num_iterations = iterations
        
        # Return results  
        map_result = {
            "class": self.labels,
            "centroid": self.centroids,
            "img": self.compressed_image,
            "number_of_iterations": self.num_iterations,
            "time_taken": self.time_taken,
        }
        
        return map_result

if __name__ == "__main__":
    kmeans = KMeansImpl()
    
    # List of images and K values to test
    images = ["parrots.png", "football.bmp", "Monet_Haystacks.jpeg"]
    k_values = [3, 6, 12, 24, 48]
    
    for image_name in images:
        print(f"--- Processing '{image_name}' ---")
        
        img_pixels = kmeans.load_image(image_name)
        
        for k in k_values:
            print(f"\nRunning K-means with K={k}...")
            
            # Run K-means compression, depending on the norm_distance value
            result = kmeans.compress(img_pixels, k, norm_distance=2)
            
            # Print statistics
            print(f"  Time taken: {result['time_taken']:.4f} seconds")
            print(f"  Number of iterations to convergence: {result['number_of_iterations']}")
            
            # Save the reconstructed image
            name_part, ext_part = image_name.rsplit('.', 1)
            output_name = f"{name_part}_k{k}.{ext_part}"
            Image.fromarray(result['img']).save(output_name)
            print(f"  Saved reconstructed image as '{output_name}'")
        print("-" * (len(image_name) + 20))