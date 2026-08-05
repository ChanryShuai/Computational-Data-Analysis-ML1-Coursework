import numpy as np
import pandas as pd
from collections import Counter

class PoliticalBlogsClustering:
    def __init__(self):
        """
        Initializes params to be needed for the clustering algorithm.
        """
        self.node_map = None
        self.labels = None
        self.adjacency_matrix = None
        self.n_nodes = 0
        self.true_labels = None

    def find_majority_labels(self, num_clusters=2):
        '''
        This method loads the data, performs spectral clustering and reports the majority labels.

        Inputs:
            num_clusters (int): The number of clusters to be created.

        Output:
            A map with the following attributes:
            1. overall_mismatch_rate: <2 decimal places>
            2. mismatch_rates: [{"majority_index": <int>, "mismatch_rate": <2 decimal places>}]
        '''
        def load_data():
            """
            Helper function to prepare raw data for analysis - load node labels and edges from text files, creating an adjacency matrix.
            """ 
            # Load nodes.txt and create a label dictionary
            # col[0]: Node ID, col[2]: Political label
            nodes = pd.read_csv('data/nodes.txt', sep='\t', header=None, usecols=[0, 2])
            nodes.columns = ['id', 'label']
            labels_dict = pd.Series(nodes.label.values, index=nodes.id).to_dict()

            # Load edges.txt and create a node dictionary
            edges = pd.read_csv('data/edges.txt', sep='\t', header=None)
            edges.columns = ['source', 'target']
            # Only find the unique nodes, and thus removing isolated nodes
            all_nodes = np.unique(edges.values)
            self.n_nodes = len(all_nodes)
            
            # Maps original node IDs to consecutive indices
            self.node_map = {node_id: i for i, node_id in enumerate(all_nodes)}
            
            # Matching true political labels to the new node indices
            self.true_labels = np.array([labels_dict[node_id] for node_id in all_nodes])

            # Create the adjacency matrix
            self.adjacency_matrix = np.zeros((self.n_nodes, self.n_nodes)) 
            for _, row in edges.iterrows():
                u, v = row['source'], row['target'] 
                u_idx, v_idx = self.node_map[u], self.node_map[v]
                self.adjacency_matrix[u_idx, v_idx] = 1
                self.adjacency_matrix[v_idx, u_idx] = 1

        def compute_laplacian():
            """
            Helper function that calculates the Laplacian matrix.
            Formula: L = I - D^(-1/2) * A * D^(-1/2)
            """
            # Degree matrix D as calculated from A
            D = np.sum(self.adjacency_matrix, axis=1)
            
            #D^(-1/2)
            D_inv_sqrt = np.diag(1.0 / np.sqrt(D))
            
            # Identity matrix
            I = np.eye(self.n_nodes)
            
            # Calculate Laplacian
            L = I - D_inv_sqrt @ self.adjacency_matrix @ D_inv_sqrt
            return L

        def kmeans_clustering(X, k, max_iters=100):
            """
            Helper function: K-Means using L2 norm.
            """ 
            np.random.seed(123)  
            centroids = X[np.random.choice(X.shape[0], k, replace=False)]
            iterations = 0
            
            while iterations < max_iters:
                # Assignment step:  
                distances = np.sqrt(((X - centroids[:, np.newaxis])**2).sum(axis=2))
                labels = np.argmin(distances, axis=0)
                # Update step: 
                new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
                
                if np.all(centroids == new_centroids):
                    break

                centroids = new_centroids
                iterations += 1

            return labels

        def spectral_clustering(k):
            """
            Helper function that performs spectral clustering.
            """
            # 1. Compute Laplacian
            L = compute_laplacian()
            
            # 2. Compute eigenpairs
            eigenvalues, eigenvectors = np.linalg.eigh(L)
            
            # 3. Select k smallest eigenvalues corresponding eigenvectors
            eigen_indices = np.argsort(eigenvalues)[:k]
            U = eigenvectors[:, eigen_indices]
            
            # 4. Normalize the eigenvector 
            norms = np.linalg.norm(U, axis=1, keepdims=True)
            U_normalized = U / norms
            
            # 5. Perform K-Means clustering
            return kmeans_clustering(U_normalized, k)

        # Load the data and perform clustering
        load_data()
        clusters = spectral_clustering(num_clusters)
        
        # Get majority labels and mismatch rates
        mismatch_rates = []
        total_mismatches = 0
        
        for i in range(num_clusters):
            # Get the true labels for all nodes in the current cluster
            cluster_indices = np.where(clusters == i)[0]
            if len(cluster_indices) == 0:
                continue

            cluster_true_labels = self.true_labels[cluster_indices]
            
            # Find the majority label: count the 0s and 1s, then finds the highest count
            majority_label = np.argmax(np.bincount(cluster_true_labels))
            majority_count = np.bincount(cluster_true_labels)[majority_label]
            
            # Calculate mismatches and the percentage for this cluster
            mismatches = len(cluster_true_labels) - majority_count
            mismatch_rate = mismatches / len(cluster_true_labels)
            total_mismatches += mismatches
            
            mismatch_rates.append({
                "majority_index": int(majority_label),
                "mismatch_rate": round(mismatch_rate, 2)
            })

        overall_mismatch_rate = total_mismatches / self.n_nodes if self.n_nodes > 0 else 0
 
        map = {
            "overall_mismatch_rate": round(overall_mismatch_rate, 2),
            "mismatch_rates": mismatch_rates
        }

        return map
 
if __name__ == "__main__":
    clustering_analysis = PoliticalBlogsClustering()
    
    k_values = [2, 5, 7, 9, 10, 30, 50]
    
    for k in k_values:
        results = clustering_analysis.find_majority_labels(num_clusters=k)
        
        print(f"\n{'='*50}")
        print(f"Analysis for k = {k} clusters")
        print(f"{'='*50}")
        
        print(f"\nOverall Mismatch Rate: {results['overall_mismatch_rate']:.2f}")
        print("\n--- Mismatch Rate per Cluster ---")
        
        for i, rate_info in enumerate(results['mismatch_rates']):
            print(f"  Cluster {i+1}:")
            print(f"    - Majority Label: {rate_info['majority_index']}")
            print(f"    - Mismatch Rate: {rate_info['mismatch_rate']:.2f}")
        print("-" * 50)