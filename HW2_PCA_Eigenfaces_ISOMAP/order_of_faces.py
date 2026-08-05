import numpy as np 
import pandas as pd
from scipy.io import loadmat
from scipy.spatial.distance import pdist,squareform
from scipy.sparse.csgraph import shortest_path
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import random

# -----------------------------------------------------------------------------
# NOTE: Do not change the parameters / return types for pre defined methods.
# -----------------------------------------------------------------------------
class OrderOfFaces:
    """
    This class handles loading and processing facial image data for dimensionality
    reduction using the ISOMAP algorithm, with PCA as an optional comparison.

    Attributes:
    ----------
    images_path : str
        Path to the .mat file containing the image dataset.

    Methods:
    -------
    get_adjacency_matrix(epsilon):
        Returns the adjacency matrix based on a given epsilon neighborhood.

    get_best_epsilon():
        Returns the best epsilon for the ISOMAP algorithm, likely based on
        graph connectivity or reconstruction error.

    isomap(epsilon):
        Computes a 2D embedding of the data using the ISOMAP algorithm.

    pca(num_dim):
        Returns a low-dimensional embedding of the data using PCA.
    """

    def __init__(self, images_path='data/isomap.mat'):
        """
        Initializes the OrderOfFaces object and loads image data from the given path.

        Parameters:
        ----------
        images_path : str
            Path to the .mat file containing the facial images dataset.
        """
        data = loadmat(images_path)
        print(f"raw data shape: {data['images'].shape}")
        self.images = data['images'].T  # transpose shape: (698 images, 4096 original features)
        print(f"Images shape: {self.images.shape}")
        print(f"Single image shape: {self.images[0].shape}") 

    def get_adjacency_matrix(self, epsilon: float) -> np.ndarray:
        """
        Constructs the adjacency matrix using epsilon neighborhoods.

        Parameters:
        ----------
        epsilon : float
            The neighborhood radius within which points are considered connected.

        Returns:
        -------
        np.ndarray
            A 2D adjacency matrix (m x m) where each entry represents distance between
            neighbors within the epsilon threshold.
        -------
        First Step: "Determine which points are neighbors on the manifold M, based on the distances d_Xi,j) between pairs of points i,j in the input space X.Connect each point to all points within some fixed radius e. These neighborhood relations are represented as a weighted graph G over the data points, with edges of weight d_(i,j) between neighboring points."
        """
        x = self.images #shape: (m, d)

        # compute the pairwise distances of X
        X_pdist = pdist(x, metric='euclidean') # pdist() calculates the pairwise distances between all datapoints in X - this is saved as a vector.

        # convert to full square matrix: pdist() commonly paired with squareform()
        X_pdist_square = squareform(X_pdist) # squareform() converts a vector-form distance vector to a square-form distance matrix.

        # apply epsilon threshold
        adjacency = np.where(X_pdist_square <= epsilon, X_pdist_square, 0)
        
        return adjacency

    def get_best_epsilon(self) -> float: 
        """
        Heuristically determines the best epsilon value for graph connectivity in ISOMAP.

        Returns:
        -------
        float
            Optimal epsilon value ensuring a well-connected neighborhood graph.
        -------  
        Second step, Isomap estimates the geodesic distances d_M(i,j) between all pairs of points on the manifold M by computing their shortest path distances d_G(i,j) in the graph G.
        
        The function used to determine the shortest path: scipy.sparse.csgraph.shortest_path -- behind the scene, this is running 'Step 2' detailed in the paper: 
        Initialize d_G(i, j) = d_X(i, j) if i, j are linked by an edge; d_G(i, j) = infinity otherwise. Then for each value of k = 1, 2, . . ., N in turn, replace all entries d_G(i, j) by min{d_G(i, j), d_G(i, k) + d_G(k, j)}. The matrix of final values D_G = {d_G(i, j)} will contain the shortest path distances between all pairs of points in G.

        """
        # try 30 different epsilon values within the pairwise distance range
        # get pairwise distances of X again
        X_pdist = pdist(self.images, metric='euclidean')
        # use distance percentiles as epsilon candidates 
        epsilons = np.percentile(X_pdist, q=np.linspace(0, 100, 30))

        for eps in epsilons:
            # get the weighted graph G
            G = self.get_adjacency_matrix(eps)
            # compute shortest path distances
            D_G = shortest_path(G, directed=False)

            # check if all distances are finite - if no infinities → graph is connected → return this epsilon
            if np.all(np.isfinite(D_G)):
                return eps  # return the first epsilon that results in a fully connected graph
        
        return epsilons[-1]  # return the largest epsilon if none are fully connected

    def isomap(self, epsilon: float) -> np.ndarray:
        np.random.seed(6740)
        """
        Applies the ISOMAP algorithm to compute a 2D low-dimensional embedding of the dataset.

        Parameters:
        ----------
        epsilon : float
            The neighborhood radius for building the adjacency graph.

        Returns:
        -------
        np.ndarray
            A (m x 2) array where each row is a 2D embedding of the original data point.

        -------
        The final step applies classical MDS (Multidimensional Scaling) to the matrix of graph distances D_G = {d_G(i,j)},constructing an embedding of the data in a d-dimensional Euclidean space Y that best preserves the manifold’s estimated intrinsic geometry.

        Let p be the p-th eigenvalue (in decreasing order) of the matrix t(D_G), and v_p^i be the i-th component of the p-th eigenvector. Then set the p-th component of the d-dimensional coordinate vector y_i equal to sqrt(lambda_p)*v_p^i.
        * d = 2 in this case for 2D embedding.
        The operator is defined by t(D) = -1/2HSH, where S is the matrix of squared distances {S_ij = D(i,j)^2}.
        H is the “centering matrix” {H_ij = delta_ij - 1/N}. We'll be calculating using H = I - (1/N)11^T, where I is the identity matrix and 1 is a column vector of all ones.
        Construct final embedding y_i = Z = v_p^i * diag(sqrt(lambda_p))); sqrt(lambda_p) acts as the scaling factor.
        """
        # calculate the geodesic distance for the given epsilon
        adjacency = self.get_adjacency_matrix(epsilon)
        D_G = shortest_path(adjacency, directed=False)

        # construct the centering matrix H
        N = D_G.shape[0]  # number of data points
        H = np.eye(N) - (1/N) * np.ones((N, N))

        # MDS transformation
        # compute the matrix of squared distances S
        S = D_G ** 2 # element-wise square
        t_D = -0.5 * H @ S @ H  # t(D) = -1/2HSH

        # eigendecomposition of t(D)
        eigenval, eigenvec = np.linalg.eigh(t_D)   
        # np.linalg.eigh returns eigenvalues in ascending order - sort in descending order to get the largest eigenvalues first
        idx = np.argsort(eigenval)[::-1]

        # build the 2D embedding using the top 2 eigenvalues and corresponding eigenvectors
        top_2_eigenval = eigenval[idx][:2]
        top_2_eigenvec = eigenvec[:, idx][:, :2]

        # construct the 2D embedding: final embedding y_i = Z = v_p^i * diag(sqrt(lambda_p)))
        Y = top_2_eigenvec * np.sqrt(top_2_eigenval)

        # VISUALIZATION of the 2D embedding - recreate the scatter plot from the lecture slides
        plt.figure(figsize=(14, 10))
        plt.scatter(Y[:, 0], Y[:, 1], c='blue', edgecolor='k', s=20, alpha=0.6)

        # Select 20 faces to display -- choose faces uniformly across the embedding space
        # Create a grid and select one face from each grid cell
        x = 4
        y = 5  
        x_bins = np.linspace(Y[:, 0].min(), Y[:, 0].max(), x + 1)
        y_bins = np.linspace(Y[:, 1].min(), Y[:, 1].max(), y + 1)

        faces = []
        for i in range(x):
            for j in range(y): 
            # Find faces in this grid cell
                x_cell = (Y[:, 0] >= x_bins[i]) & (Y[:, 0] < x_bins[i+1])
                y_cell = (Y[:, 1] >= y_bins[j]) & (Y[:, 1] < y_bins[j+1])
                cell = x_cell & y_cell

                if np.any(cell): 
                    faces_in_cell = np.where(cell)[0]
                    random_face = np.random.choice(faces_in_cell)
                    faces.append(random_face)
     
        for face in faces:
            img = self.images[face].reshape(64, 64)  # reshape to original image dimensions
            img = np.rot90(img, k=-1) # rotate for correct orientation
            x0, y0 = Y[face, 0], Y[face, 1] 
            plt.scatter(x0, y0, s=100, facecolors='none', edgecolors='red', linewidth=1, zorder=12) 
            plt.imshow(img, cmap='gray', extent=(x0-3, x0+3, y0-3.5-3, y0-3.5+3), zorder=10)

        plt.title(f"ISOMAP 2D Embedding (epsilon = {epsilon})")
        plt.xlim(-60, 60)
        plt.ylim(-50, 40) 
        plt.show()

        return Y

    def pca(self, num_dim: int) -> np.ndarray:
        np.random.seed(6740)
        """
        Applies PCA to reduce the dataset to a specified number of dimensions.

        Parameters:
        ----------
        num_dim : int
            Number of principal components to project the data onto.

        Returns:
        -------
        np.ndarray
            A (m x num_dim) array representing the dataset in a reduced PCA space.

        -------
        Using PCA package from sklearn.decomposition 
        """ 
        pca_model = PCA(n_components=num_dim)
        # compute princial components and transform the data
        pca_Y = pca_model.fit_transform(self.images)

        # VISUALIZATION of the 2D embedding - recreate the scatter plot from the lecture slides
        plt.figure(figsize=(14, 10))
        plt.scatter(pca_Y[:, 0], pca_Y[:, 1], c='blue', edgecolor='k', s=20, alpha=0.6)

        # Select 20 faces to display -- choose faces uniformly across the embedding space
        # Create a grid and select one face from each grid cell
        x = 4
        y = 5  
        x_bins = np.linspace(pca_Y[:, 0].min(), pca_Y[:, 0].max(), x + 1)
        y_bins = np.linspace(pca_Y[:, 1].min(), pca_Y[:, 1].max(), y + 1)

        faces = []
        for i in range(x):
            for j in range(y): 
            # Find faces in this grid cell
                x_cell = (pca_Y[:, 0] >= x_bins[i]) & (pca_Y[:, 0] < x_bins[i+1])
                y_cell = (pca_Y[:, 1] >= y_bins[j]) & (pca_Y[:, 1] < y_bins[j+1])
                cell = x_cell & y_cell

                if np.any(cell): 
                    faces_in_cell = np.where(cell)[0]
                    random_face = np.random.choice(faces_in_cell)
                    faces.append(random_face)
         
        for face in faces:
            img = self.images[face].reshape(64, 64)  # reshape to original image dimensions
            img = np.rot90(img, k=-1) # rotate for correct orientation
            x0, y0 = pca_Y[face, 0], pca_Y[face, 1] 
            plt.scatter(x0, y0, s=100, facecolors='none', edgecolors='red', linewidth=1, zorder=12) 
            plt.imshow(img, cmap='gray', extent=(x0-1, x0+1, y0-1.5-1, y0-1.5+1), zorder=10)

        plt.title(f"PCA 2 Principal Components")
        plt.xlim(-20, 20)
        plt.ylim(-15, 20) 
        plt.show()

        return pca_Y

# Run the code and build visualization plots
if __name__ == "__main__":
    # Initialize the OrderOfFaces object
    order_faces = OrderOfFaces('data/isomap.mat')
    
    print(f"Loaded {order_faces.images.shape[0]} images with {order_faces.images.shape[1]} features each") 
    
    # Find the best epsilon
    print("Finding best epsilon...")
    best_epsilon = order_faces.get_best_epsilon()
    print(f"Best epsilon: {best_epsilon}")
    ''' 
    # Apply ISOMAP with the best epsilon - 2D embedding
    print("Applying ISOMAP...")
    isomap_embedding = order_faces.isomap(best_epsilon)
    print(f"ISOMAP embedding shape: {isomap_embedding.shape}")
    
    # Apply PCA for comparison - 2 principal components
    print("Applying PCA...")
    pca_embedding = order_faces.pca(2) # selecting 2 principal components as with ISOMAP 2D embedding
    print(f"PCA embedding shape: {pca_embedding.shape}")
     
    # Visualize the nearest neighbor graph using the best epsilon
    adjacency = order_faces.get_adjacency_matrix(best_epsilon) 

    # PLOT 1: Visualize the adjacency matrix  
    plt.figure(figsize=(10, 8))
    plt.imshow(adjacency, cmap='viridis', aspect='auto')
    plt.colorbar(label='Distance')
    plt.title(f'Adjacency Matrix Heatmap (epsilon = {best_epsilon:.2f})')
    plt.xlabel('Image Index')
    plt.ylabel('Image Index')
    plt.show()
    '''
    # Export 8 sample face images 
    sample_faces = [50, 150, 250, 350, 450, 550, 600, 650]  # 8 different faces

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Sample Face Images from Dataset', fontsize=16)

    for i, face_id in enumerate(sample_faces):
        row, col = i // 4, i % 4
        # Get and display the face image
        face_img = order_faces.images[face_id].reshape(64, 64)
        face_img = np.rot90(face_img, k=-1)  # Correct orientation
        axes[row, col].imshow(face_img, cmap='gray')
        axes[row, col].set_title(f'Face {face_id}', fontsize=12)
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.show()
    '''
    # PLOT 2: use Gephi 
    print(f"Exporting CSV to Gephi for visualization of nearest neighbor graph with epsilon = {best_epsilon:.2f}") # Gephi takes edges and nodes in CSV
    edges = []
    n = adjacency.shape[0]

    for i in range(n):
        for j in range(i+1, n):
            if adjacency[i, j] > 0:
                edges.append([i, j, adjacency[i, j]])
    # Export to CSV
    edges_df = pd.DataFrame(edges, columns=['Source', 'Target', 'Weight'])
    edges_df.to_csv(f"order_of_faces_NNG_eps_{best_epsilon:.2f}_edges.csv", index=False)
    print(f"Exported order_of_faces_NNG_eps_{best_epsilon:.2f}_edges.csv")   
    '''