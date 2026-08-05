# -----------------------------------------------------------------------------
# NOTE: This file consists of 2 classes

# 1. EigenFacesResult - This class should not be modified. Gradescope will use the output of run() 
# method in this format.
# 2. EigenFaces - This is class which will implement the eigen faces algorithm and return the results.  
# -----------------------------------------------------------------------------
import numpy as np
import os
from PIL import Image
from skimage.transform import resize
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# NOTE: This class should NOT be modified.
# Gradescope will depend on the structure of this class as defined. 
# -----------------------------------------------------------------------------
class EigenFacesResult:
    """    
    A structured container for storing the results of the EigenFaces computation.

    Attributes
    ----------
    subject_1_eigen_faces : np.ndarray
        A (6, a, b) array representing the top 6 eigenfaces for subject 1.
        A plt.imshow(map['subject_1_eigen_faces'][0]) should display first in a eigen face for subject 1

    subject_2_eigen_faces : np.ndarray
        A (6, a, b) array representing the top 6 eigenfaces for subject 2.
        A plt.imshow(map['subject_2_eigen_faces'][0]) should display first in a eigen face for subject 2

    s11 : float
        Projection residual of subject 1 test image on subject 1 eigenfaces.

    s12 : float
        Projection residual of subject 2 test image on subject 1 eigenfaces.

    s21 : float
        Projection residual of subject 1 test image on subject 2 eigenfaces.

    s22 : float
        Projection residual of subject 2 test image on subject 2 eigenfaces.
    """

    def __init__(
        self,
        subject_1_eigen_faces: np.ndarray,
        subject_2_eigen_faces: np.ndarray,
        s11: float,
        s12: float,
        s21: float,
        s22: float
    ):
        self.subject_1_eigen_faces = subject_1_eigen_faces
        self.subject_2_eigen_faces = subject_2_eigen_faces
        self.s11 = s11
        self.s12 = s12
        self.s21 = s21
        self.s22 = s22
    
# -----------------------------------------------------------------------------
# NOTE: Do not change the parameters / return types for pre defined methods.
# -----------------------------------------------------------------------------
class EigenFaces:
    """
    This class handles loading facial images for two subjects, computing eigenfaces
    via PCA, and evaluating projection residuals for test images.

    Methods
    -------
    run():
        Computes the eigenfaces for each subject and the projection residuals for test images.
    """

    def __init__(self, images_root_directory="data/yalefaces"):
        """
        Initializes the EigenFaces object and loads all relevant facial images from the specified directory.

        Parameters
        ----------
        images_root_directory : str
            The path to the root directory containing subject images.
        """
        self.images_root_directory = images_root_directory

        # Load images for both training images and test images for both subjects.
        s1_training = [] # Shape: (m_images, n_pixels)
        s2_training = []
        s1_test = None # Shape: (n_pixels,)
        s2_test = None 

        for filename in os.listdir(images_root_directory):  
            # Get image path 
            filepath = os.path.join(images_root_directory, filename)
            # Load image and convert to grayscale
            img = Image.open(filepath).convert("L")
            img_array = np.array(img)

            # Downsample by a factor of 4 and vectorize: 
            # Using skimage.transform to resize()
            # image.flatten() vectorizes a multi-dimensional image array / matrix into a single, 1D array.
            # Each Image's Original shape: (243, 320) -> Downsampled shape: (60, 80) -> Flattened size: (4800,)
            downsampling_size = img_array.shape[0] // 4, img_array.shape[1] // 4   
            processed_image = resize(img_array, downsampling_size, anti_aliasing=True).flatten() 

            ''' 
            print(f"Processing {filename}:")
            print(f"  Original shape: {img_array.shape}")
            print(f"  Downsampled shape: {downsampling_size}")
            print(f"  Flattened size: {processed_image.shape}")
            ''' 
            # Categorize and store images
            if filename.startswith("subject01"):
                if filename.endswith("test.gif"):
                    s1_test = processed_image
                else:
                    s1_training.append(processed_image)
            elif filename.startswith("subject02"):
                if filename.endswith("test.gif"):
                    s2_test = processed_image
                else:
                    s2_training.append(processed_image)

        self.s1_training = np.array(s1_training) # Shape: (m_images, n_pixels) - each row is a flattened image
        self.s2_training = np.array(s2_training)
        self.s1_test = s1_test
        self.s2_test = s2_test
        self.image_shape = downsampling_size  # Store the shape of the downsampled images
        
    def run(self) -> EigenFacesResult:
        """
        Computes eigenfaces for both subjects and projection residuals
        for test images using those eigenfaces.

        Returns
        -------
        EigenFacesResult
            Object containing eigenfaces and residuals for both subjects.
        """
        # Perform PCA on training Subject 1 and 2
        # 1. Subject 1
        # Compute mean and subtract to center the data
        mean_s1 = np.mean(self.s1_training, axis=0)
        centered_s1_training = self.s1_training - mean_s1 # Shape: (m_images, n_pixels) each row is a centered image
 
        print(f"S1 training shape: {self.s1_training.shape}")
        print(f"S2 training shape: {self.s2_training.shape}")
        print(f"Centered S1 training shape: {centered_s1_training.shape}")

        # Perform Single Value Decomposition using numpy's linalg.svd: M (|R n x m) = U ⋅ Σ ⋅ Vᵀ  
        U1, Sigma1, Vt1 = np.linalg.svd(centered_s1_training, full_matrices=False)
        print(f"U1 shape: {U1.shape}")
        print(f"Vt1 shape: {Vt1.shape}")
        
        # Get top 6 eigenfaces
        eigenfaces_1_flat = Vt1[:6]  # Shape: (6, n_pixels)  keep flattned for calculations
        print(eigenfaces_1_flat.shape)
        print(*self.image_shape)
        eigenfaces_1 = Vt1[:6].reshape((6, *self.image_shape))  # Shape: (6, height, width) - for visulization

        # 2. Subject 2
        # Compute mean and subtract to center the data
        mean_s2 = np.mean(self.s2_training, axis=0)
        centered_s2_training = self.s2_training - mean_s2
        
        # Perform Single Value Decomposition using numpy's linalg.svd: A = U ⋅ Σ ⋅ Vᵀ
        U2, Sigma2, Vt2 = np.linalg.svd(centered_s2_training, full_matrices=False)
        # Get top 6 eigenfaces
        eigenfaces_2_flat = Vt2[:6]  
        eigenfaces_2 = Vt2[:6].reshape((6, *self.image_shape))   

        # Perform face recognition task on test Subject 1 and 2
        # Formula as given: s_ij = ||test_image_j - eigenface_i * eigenface_i^T * test_image_j||^2

        # Report all four scores: sij, i = 1,2, j = 1,2
        # S11: Subject 1 test image projected onto Subject 1 eigenfaces
        centered_s11_test = self.s1_test - mean_s1
        projection_s11 = eigenfaces_1_flat.T @ (eigenfaces_1_flat @ centered_s11_test)
        projection_residual_s11 = np.sum((centered_s11_test - projection_s11) ** 2)

        # S12: Subject 1 test image projected onto Subject 2 eigenfaces
        centered_s12_test = self.s1_test - mean_s2
        projection_s12 = eigenfaces_2_flat.T @ (eigenfaces_2_flat @ centered_s12_test)
        projection_residual_s12 = np.sum((centered_s12_test - projection_s12) ** 2)

        # S21: Subject 2 test image projected onto Subject 1 eigenfaces
        centered_s21_test = self.s2_test - mean_s1
        projection_s21 = eigenfaces_1_flat.T @ (eigenfaces_1_flat @ centered_s21_test)
        projection_residual_s21 = np.sum((centered_s21_test - projection_s21) ** 2)

        # S22: Subject 2 test image projected onto Subject 2 eigenfaces
        centered_s22_test = self.s2_test - mean_s2
        projection_s22 = eigenfaces_2_flat.T @ (eigenfaces_2_flat @ centered_s22_test)
        projection_residual_s22 = np.sum((centered_s22_test - projection_s22) ** 2)

        return EigenFacesResult(
            subject_1_eigen_faces=eigenfaces_1,
            subject_2_eigen_faces=eigenfaces_2,
            s11=projection_residual_s11,
            s12=projection_residual_s12,
            s21=projection_residual_s21,
            s22=projection_residual_s22
        )
    

if __name__ == "__main__":
    
    # Initialize and run the EigenFaces algorithm
    ef = EigenFaces()
    result = ef.run()

    # Plot the first 6 eigenfaces for both subjects
    fig, axes = plt.subplots(2, 6, figsize=(15, 5))

    # Subject 1 eigenfaces (top row)
    for i in range(6):
        axes[0, i].imshow(result.subject_1_eigen_faces[i], cmap='gray')
        axes[0, i].set_title(f'S1 Eigenface {i+1}')
        axes[0, i].axis('off')

    # Subject 2 eigenfaces (bottom row)
    for i in range(6):
        axes[1, i].imshow(result.subject_2_eigen_faces[i], cmap='gray')
        axes[1, i].set_title(f'S2 Eigenface {i+1}')
        axes[1, i].axis('off')

    plt.suptitle('Top 6 Eigenfaces for Subject 1 (top) and Subject 2 (bottom)', fontsize=14)
    plt.tight_layout()
    plt.show()

    # Data information
    print(f"Subject 1 training images shape: {ef.s1_training.shape}")
    print(f"Subject 2 training images shape: {ef.s2_training.shape}")
    print(f"Subject 1 test images shape: {ef.s1_test.shape}")
    print(f"Subject 2 test images shape: {ef.s2_test.shape}")
    print(f"Downsampled image shape: {ef.image_shape}")
    print(f"Eigenfaces shape: {result.subject_1_eigen_faces.shape}")
    print("="*50)

    # Analysis results 
    print("FACE RECOGNITION RESULTS:")
    print("="*50)
    print(f"s11 (Subject 1 test on Subject 1 eigenfaces): {result.s11:.4f}")
    print(f"s12 (Subject 2 test on Subject 1 eigenfaces): {result.s12:.4f}")
    print(f"s21 (Subject 1 test on Subject 2 eigenfaces): {result.s21:.4f}")
    print(f"s22 (Subject 2 test on Subject 2 eigenfaces): {result.s22:.4f}")
     
    print("\nFACE RECOGNITION ANALYSIS:")
    print(f"Subject 1 test image: s11 ({result.s11:.4f}) vs s21 ({result.s21:.4f})")
    if result.s11 < result.s21:
        print("→ Subject 1 test image is CORRECTLY classified as Subject 1")
    else:
        print("→ Subject 1 test image is INCORRECTLY classified as Subject 2")
    
    print(f"Subject 2 test image: s12 ({result.s12:.4f}) vs s22 ({result.s22:.4f})")
    if result.s22 < result.s12:
        print("→ Subject 2 test image is CORRECTLY classified as Subject 2")
    else:
        print("→ Subject 2 test image is INCORRECTLY classified as Subject 1")