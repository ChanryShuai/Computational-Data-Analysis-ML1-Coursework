import numpy as np
import matplotlib.pyplot as plt 
from matplotlib.ticker import MaxNLocator
from sklearn.decomposition import PCA
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans

class EstimationOptimization:
    def __init__(self, max_iter=100, tol=1e-6):
        # standard KM algorithm setup, stops when either:
        self.max_iter = max_iter # Reached max number of iterations
        self.tol = tol # Tolerance for convergence <tol
        
        self.n_components = 2  # Two digits: 2 and 6
        self.n_features = 4   # number of principal components after PCA 

        # Initialize all attributes
        self.X = None
        self.y = None
        self.X_pca = None
        self.n_samples = None
        self.pca = None
        
        # EM parameters
        self.pi = None
        self.mu = None
        self.sigma = None
        self.posterior = None
        self.log_likelihoods = []
    
    def load_data(self, digits=[2, 6]):
        """Load MNIST data and filter for digits [2, 6]"""
        print("\n" + "="*50) 
        print(f"LOADING MNIST DATA...")

        # Using MNIST data from .dat files
        # The data matrix 'images' is of size 784 x 1990 (1990 images total; each column is a 28x28 image vectorized)
        data = np.loadtxt('data/data.dat')  # 784 x 1990
        labels = np.loadtxt('data/label.dat')  # 1990 true labels of the data
        
        # Transpose data so each row is a sample (1990 x 784)
        self.X = data.T  # 1990 x 784
        self.y = labels
        
        print(f"Loaded {len(self.X)} samples")
        for digit in digits:
            count = np.sum(self.y == digit)
            print(f"Digit {digit}: {count} samples")
        
        return self.X, self.y
    
    def apply_pca(self, n_components=None):
        """Apply PCA to reduce dimensionality to 4-dimensional vectors""" 

        print("\n" + "="*50) 
        print(f"APPLYING PCA ...")
        
        # using scikit-learn's PCA
        self.pca = PCA(n_components=n_components) # creating n-D PCA object
        self.X_pca = self.pca.fit_transform(self.X) # fitting the data
        self.n_samples = len(self.X_pca) 
        
        # checking PCA results
        explained_var_ratio = self.pca.explained_variance_ratio_
        total_var = np.sum(explained_var_ratio)
        
        print(f"PCA completed. Shape: {self.X_pca.shape}")
        print(f"Explained variance ratio: {explained_var_ratio}")
        print(f"Total variance explained: {total_var:.4f}")
        
        return self.X_pca

    def initialize_EM_params(self):
        """
        Initialize EM parameters for GMM: 
            means (μ_1, μ_2): random Gaussian vector with zero mean
            covariances (Σ_1, Σ_2): 2 Gaussian random matrix (n x n): S1 and S2 
                -> Σ_1 = S1S1^T + I_n, and Σ_2 = S2S2ᵀ + I_n
                (I_n is the identity matrix n x n)
            prior probabilities (π_1, π_2): randomly chosen mixture component - "weights"
        """
        np.random.seed(1782)   

        # Initially, choose the prior probabilities to be equal: (π_1, π_2)
        self.pi = np.array([0.5, 0.5])
        print(f"Prior probabilities: {self.pi}")

        # Means: generate 2 random Gaussian vectors with zero-means 
        self.mu = np.array([
            np.random.multivariate_normal(np.zeros(self.n_features), np.eye(self.n_features)),
            np.random.multivariate_normal(np.zeros(self.n_features), np.eye(self.n_features))
        ])

        # Covariances: 
        # Generate two random 4 x 4 matrices, S_1 and S_2, from a standard Gaussian distribution.
        S1 = np.random.randn(self.n_features, self.n_features)
        S2 = np.random.randn(self.n_features, self.n_features)
        # Σ_1 = S1S1^T + I_n and Σ_2 = S2S2^T + I_n 
        self.sigma = np.array([
            S1 @ S1.T + np.eye(self.n_features),
            S2 @ S2.T + np.eye(self.n_features)
        ])
         
    def E_step(self):
        """E-step: estimate responsibilities (posterior probabilities / weights)"""
        self.posterior = np.zeros((self.n_samples, self.n_components))
       
        # Bayes' Rule: posterior = likelihood * prior / normalizing constant
        # Compute likelihood for each component
        for k in range(self.n_components):
            # likelihood: p(x|k) = MultivariateNormal(x | mu_k, sigma_k)
            likelihood = multivariate_normal.pdf(self.X_pca, self.mu[k], self.sigma[k])
            # posterior: p(k|x) = π_k * p(x|k) / p(x)
            # Numerator: π_k * p(x_i | k) where π_k is the prior p(k)
            # Denominator (normalization constant): marginal likelihood p(x_i) = Σ_j π_j * p(x_i | k_j)
            # Unnormalized Numerator
            self.posterior[:, k] = self.pi[k] * likelihood

        # Divide to normalize to get posterior probabilities
        x_marginal = self.posterior.sum(axis=1, keepdims=True)
        x_marginal = np.clip(x_marginal, 1e-10, None)
        self.posterior = self.posterior / x_marginal 

    def M_step(self):
        """M-step: Optimization step to update parameters using maximum likelihood estimates"""
        # Nk = Σ_i γ(z_ik) = weighted responsibilities assigned to each component
        Nk = self.posterior.sum(axis=0)

        # Update mixing coefficients (π_k) = Nk / m = 1/m * Σ_i γ(z_ik)
        self.pi = Nk / self.n_samples
        
        # Update means (μ_k) using posterior as the weighting factor 
        # mu_k = Σ_i γ(z_ik) * x_i / Nk
        for k in range(self.n_components):
            if Nk[k] > 1e-10:   
                weighted_sum = (self.posterior[:, k:k+1] * self.X_pca).sum(axis=0)
                self.mu[k] = weighted_sum / Nk[k]

        # Update covariances (Σ_k)
        # sigma_k = Σ_i γ(z_ik) * (x_i - mu_k)(x_i - mu_k)^T / Nk
        for k in range(self.n_components):
            if Nk[k] > 1e-10:   # Add safety check
                # x_i - mu_k
                diff = self.X_pca - self.mu[k]
                # Numerator 
                weighted_cov = np.zeros((self.n_features, self.n_features))
                for i in range(self.n_samples):
                    weighted_cov += self.posterior[i, k] * np.outer(diff[i], diff[i])
                # /Nk
                self.sigma[k] = weighted_cov / Nk[k]
                # Add regularization to prevent singular covariance matrices
                self.sigma[k] += np.eye(self.n_features) * 1e-6

    def compute_log_likelihood(self):
        """
        Compute log-likelihood: After each M-step, calculate the log-likelihood of the data given the current parameters. 
        This checks for convergence.
        Log-Likelihood = sum of component likelihoods: sum(log(π₁ * PDF(xᵢ | μ₁, Σ₁) + π₂ * PDF(xᵢ | μ₂, Σ₂))) for all i.
        """
        log_likelihood = 0
        for i in range(self.n_samples):
            # Mixture likelihood for sample i
            mix_likelihood = 0
            for k in range(self.n_components):
                component_likelihood = multivariate_normal.pdf(self.X_pca[i], self.mu[k], self.sigma[k])
                mix_likelihood += self.pi[k] * component_likelihood

            # Add log of mixture likelihood (with numerical stability)
            log_likelihood += np.log(max(mix_likelihood, 1e-10))

        return log_likelihood

    def run_EM(self):
        """Run EM algorithm""" 

        print("\n" + "="*50) 
        print("RUNNING EM ALGORITHM...")
        self.initialize_EM_params()
        
        prev_likelihood = -np.inf
        for iteration in range(self.max_iter):
            self.E_step()
            self.M_step()
            current_likelihood = self.compute_log_likelihood()
            self.log_likelihoods.append(current_likelihood)

            if abs(current_likelihood - prev_likelihood) < self.tol:
                print(f"Converged after {iteration + 1} iterations")
                break
            prev_likelihood = current_likelihood
            
            if (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}: LL = {current_likelihood:.4f}")

        print(f"Final log-likelihood: {current_likelihood:.4f}")
        '''
        # Plot log-likelihood convergence
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(self.log_likelihoods)+1), self.log_likelihoods, 'b-o', markersize=4) 
        # using integer x-axis
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.title('EM Algorithm Convergence')
        plt.xlabel('Num of Iterations')
        plt.ylabel('Log-Likelihood')
        plt.grid(True, alpha=0.3)
        plt.show()
        '''
        
    def EM_params_plots(self):
        # params
        print("\n" + "="*50)
        print("EM PARAMETER ESTIMATES") 
        print("Numerical Weights: ", self.pi)
        print("Means: ", self.mu)
        print("Covariances: ", self.sigma)

        # Plot mean of each components
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        # Inverse transform / mapping means back to original 784D space
        original_space_mu = self.pca.inverse_transform(self.mu) 
        for k in range(self.n_components):
            # Reformat back to 28x28 image
            original_mean_image = original_space_mu[k].reshape(28, 28)
            axes[k].imshow(original_mean_image, cmap='gray', interpolation='nearest')
            axes[k].set_title(f'Component {k+1} Mean\n(π_{k+1} = {self.pi[k]:.3f})')
            axes[k].axis('off')

        plt.suptitle('"Average" Images for Each Gaussian Component', fontsize=14)
        plt.tight_layout()
        plt.show()

        # Plot the two 4x4 covariance matrices as heatmaps
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))  
        
        for k in range(self.n_components):
            # Create heatmap of covariance matri
            im = axes[k].imshow(self.sigma[k], cmap='viridis', interpolation='nearest')
            axes[k].set_title(f'Component {k+1}') 
            # Add colorbar
            plt.colorbar(im, ax=axes[k], fraction=0.046, pad=0.04)    
            
            # Display the values
            for i in range(self.n_features):
                for j in range(self.n_features):
                    text = axes[k].text(j, i, f'{self.sigma[k][i, j]:.2f}',
                                       ha="center", va="center", color="white", fontsize=8)

        plt.suptitle('Covariance Matrices Heatmap for Each Gaussian Component', fontsize=14)
        plt.show()
 
    def EM_classification(self):
        """
        Use posterior probabilities to classify digits and compute misclassification rates
        """ 
        print("\n" + "="*50)
        print("CLASSIFICATION RESULTS") 
        
        # Get KM predicted labels (these are component with highest posterior probability / weights)
        taus = np.argmax(self.posterior, axis=1)
        
        # Get true labels
        truelabel_2 = (self.y == 2)
        truelabel_6 = (self.y == 6) 
        truenum_2 = np.sum(truelabel_2)
        truenum_6 = np.sum(truelabel_6)

        print(f"True digit counts:")
        print(f"  Digit 2: {truenum_2} samples")
        print(f"  Digit 6: {truenum_6} samples")

        # As EM is unsupervised, it does not know which component corresponds to which digit, we'll need to determine the better mapping
        # Mapping 1: Component 0 - 2, Component 1 - 6
        M1_2correct = np.sum((taus == 0) & truelabel_2)
        M1_6correct = np.sum((taus == 1) & truelabel_6)
        M1_total_correct = M1_2correct + M1_6correct
        M1_accuracy = M1_total_correct / len(self.y)

        # Mapping 2: Component 0 - 6, Component 1 - 2
        M2_2correct = np.sum((taus == 1) & truelabel_2)
        M2_6correct = np.sum((taus == 0) & truelabel_6)
        M2_total_correct = M2_2correct + M2_6correct
        M2_accuracy = M2_total_correct / len(self.y)

        # Choose the better mapping
        if M1_accuracy >= M2_accuracy:
            best_M = "Component 0 → Digit 2, Component 1 → Digit 6"
            correct_2 = M1_2correct
            correct_6 = M1_6correct
            total_accuracy = M1_accuracy

            # Misclassifications for this mapping
            miss_2 = truenum_2 - correct_2
            miss_6 = truenum_6 - correct_6

            # Confusion matrix
            print(f"\nConfusion Matrix:") 
            print("                 Confusion")
            print("                Component 0  Component 1")
            print(f"True Digit 2        {np.sum((taus == 0) & truelabel_2):4d}        {np.sum((taus == 1) & truelabel_2):4d}")
            print(f"True Digit 6        {np.sum((taus == 0) & truelabel_6):4d}        {np.sum((taus == 1) & truelabel_6):4d}")
        else:
            best_M= "Component 0 → Digit 6, Component 1 → Digit 2"
            correct_2 = M2_2correct
            correct_6 = M2_6correct
            total_accuracy = M2_accuracy

            # Misclassifications for this mapping
            miss_2 = truenum_2 - correct_2
            miss_6 = truenum_6 - correct_6

            # Confusion matrix
            print("                 Confusion")
            print("                Component 0  Component 1")
            print(f"True Digit 2        {np.sum((taus == 1) & truelabel_2):4d}        {np.sum((taus == 0) & truelabel_2):4d}")
            print(f"True Digit 6        {np.sum((taus == 0) & truelabel_6):4d}        {np.sum((taus == 1) & truelabel_6):4d}")
        
        # Calculate accuracy and misclassification rates
        accuracy_2 = correct_2 / truenum_2
        accuracy_6 = correct_6 / truenum_6
        miss_rate_2 = miss_2 / truenum_2
        miss_rate_6 = miss_6 / truenum_6

        print(f"\nBest component-to-digit mapping: {best_M}")

        print(f"\nClassification Results:")
        print(f"  Digit 2: {correct_2}/{truenum_2} correct")
        print(f"  Digit 6: {correct_6}/{truenum_6} correct")
        print(f"  Overall: {correct_2 + correct_6}/{len(self.y)} correct")
        
        print(f"\nAccuracy by digit:")
        print(f"  Digit 2 accuracy: {accuracy_2:.4f} ({accuracy_2*100:.2f}%)")
        print(f"  Digit 6 accuracy: {accuracy_6:.4f} ({accuracy_6*100:.2f}%)")
        print(f"  Overall accuracy: {total_accuracy:.4f} ({total_accuracy*100:.2f}%)")
        
        print(f"\nMisclassification Rates:")
        print(f"  Digit 2 misclassification rate: ({miss_rate_2*100:.2f}%)")
        print(f"  Digit 6 misclassification rate: ({miss_rate_6*100:.2f}%)")
        print(f"  Overall misclassification rate: ({(1-total_accuracy)*100:.2f}%)")

        results = {
            'accuracy_digit_2': accuracy_2,
            'accuracy_digit_6': accuracy_6,
            'misclass_rate_digit_2': miss_rate_2,
            'misclass_rate_digit_6': miss_rate_6,
            'overall_accuracy': total_accuracy,
            'overall_misclass_rate': 1 - total_accuracy,
            'best_mapping': best_M,
            'predicted_components': taus
        }
        
        return results

    def run_KM(self):
        """
        Perform K-means clustering with K=2 and compare with GMM results
        """
        print("\n" + "="*50)
        print("K-MEANS CLUSTERING COMPARISON") 
            
        # K-means
        KM = KMeans(n_clusters=2, random_state=1782, n_init=10)
        KM_labels = KM.fit_predict(self.X_pca)
        KM_centers = KM.cluster_centers_

        print(f"K-means completed with {len(np.unique(KM_labels))} clusters")

        # Get true labels
        truelabel_2 = (self.y == 2)
        truelabel_6 = (self.y == 6) 
        truenum_2 = np.sum(truelabel_2)
        truenum_6 = np.sum(truelabel_6)

        # Try both possible mappings (same logic as EM)
        # Mapping 1: Cluster 0 → Digit 2, Cluster 1 → Digit 6
        M1_2correct = np.sum((KM_labels == 0) & truelabel_2)
        M1_6correct = np.sum((KM_labels == 1) & truelabel_6)
        M1_total_correct = M1_2correct + M1_6correct
        M1_accuracy = M1_total_correct / len(self.y)

        # Mapping 2: Cluster 0 → Digit 6, Cluster 1 → Digit 2
        M2_2correct = np.sum((KM_labels == 1) & truelabel_2)
        M2_6correct = np.sum((KM_labels == 0) & truelabel_6)
        M2_total_correct = M2_2correct + M2_6correct
        M2_accuracy = M2_total_correct / len(self.y)

        # Choose the better mapping
        if M1_accuracy >= M2_accuracy:
            best_M = "Cluster 0 → Digit 2, Cluster 1 → Digit 6"
            correct_2 = M1_2correct
            correct_6 = M1_6correct
            total_accuracy = M1_accuracy
            miss_2 = truenum_2 - correct_2
            miss_6 = truenum_6 - correct_6
                
            print(f"\nK-means Confusion")
            print("                Cluster 0  Cluster 1")
            print(f"True Digit 2        {np.sum((KM_labels == 0) & truelabel_2):4d}        {np.sum((KM_labels == 1) & truelabel_2):4d}")
            print(f"True Digit 6        {np.sum((KM_labels == 0) & truelabel_6):4d}        {np.sum((KM_labels == 1) & truelabel_6):4d}")
        else:
            best_M = "Cluster 0 → Digit 6, Cluster 1 → Digit 2"
            correct_2 = M2_2correct
            correct_6 = M2_6correct
            total_accuracy = M2_accuracy
            miss_2 = truenum_2 - correct_2
            miss_6 = truenum_6 - correct_6

            print(f"\nK-means Confusion")
            print("                Cluster 0  Cluster 1")
            print(f"True Digit 2        {np.sum((KM_labels == 1) & truelabel_2):4d}        {np.sum((KM_labels == 0) & truelabel_2):4d}")
            print(f"True Digit 6        {np.sum((KM_labels == 1) & truelabel_6):4d}        {np.sum((KM_labels == 0) & truelabel_6):4d}")

            # K-means performance
            KM_accuracy_2 = correct_2 / truenum_2
            KM_accuracy_6 = correct_6 / truenum_6
            KM_miss_rate_2 = miss_2 / truenum_2
            KM_miss_rate_6 = miss_6 / truenum_6

            print(f"\nK-means Results:")
            print(f"Best cluster-to-digit mapping: {best_M}")
            print(f"\nK-means Classification Results:")
            print(f"  Digit 2: {correct_2}/{truenum_2} correct")
            print(f"  Digit 6: {correct_6}/{truenum_6} correct")
            print(f"  Overall: {correct_2 + correct_6}/{len(self.y)} correct")
            
            print(f"\nK-means Accuracy by digit:")
            print(f"  Digit 2 accuracy: ({KM_accuracy_2*100:.2f}%)")
            print(f"  Digit 6 accuracy: ({KM_accuracy_6*100:.2f}%)")
            print(f"  Overall accuracy: ({total_accuracy*100:.2f}%)")
            
            print(f"\nK-means Misclassification Rates:")
            print(f"  Digit 2 misclassification rate: {KM_miss_rate_2:.4f} ({KM_miss_rate_2*100:.2f}%)")
            print(f"  Digit 6 misclassification rate: {KM_miss_rate_6:.4f} ({KM_miss_rate_6*100:.2f}%)")
            print(f"  Overall misclassification rate: {1-total_accuracy:.4f} ({(1-total_accuracy)*100:.2f}%)")
            
            return {
                'kmeans_labels': KM_labels,
                'kmeans_centers': KM_centers,
                'accuracy_digit_2': KM_accuracy_2,
                'accuracy_digit_6': KM_accuracy_6,
                'misclass_rate_digit_2': KM_miss_rate_2,
                'misclass_rate_digit_6': KM_miss_rate_6,
                'overall_accuracy': total_accuracy,
                'overall_misclass_rate': 1 - total_accuracy
            }

    def compare_EM_vs_KMeans(self):
        """
        Compare EM/GMM results with K-means results
        """
        print("\n" + "="*60)
        print("EM/GMM vs K-MEANS PERFORMANCE COMPARISON") 
        
        # Get EM results
        em_results = self.EM_classification()
        
        # Get K-means results  
        kmeans_results = self.run_kmeans_comparison()
        
        # Comparison table
        print(f"\n{'Metric':<30} {'EM/GMM':<15} {'K-means':<15} {'Winner':<10}")
        print("-" * 70)
        
        # Overall accuracy
        em_overall = em_results['overall_accuracy']
        km_overall = kmeans_results['overall_accuracy']
        winner_overall = "EM/GMM" if em_overall > km_overall else "K-means" if km_overall > em_overall else "Tie"
        print(f"{'Overall Accuracy':<30} {em_overall:.4f}{'':<7} {km_overall:.4f}{'':<7} {winner_overall:<10}")
        
        # Digit 2 accuracy
        em_acc_2 = em_results['accuracy_digit_2']
        km_acc_2 = kmeans_results['accuracy_digit_2']
        winner_2 = "EM/GMM" if em_acc_2 > km_acc_2 else "K-means" if km_acc_2 > em_acc_2 else "Tie"
        print(f"{'Digit 2 Accuracy':<30} {em_acc_2:.4f}{'':<7} {km_acc_2:.4f}{'':<7} {winner_2:<10}")
        
        # Digit 6 accuracy
        em_acc_6 = em_results['accuracy_digit_6']
        km_acc_6 = kmeans_results['accuracy_digit_6']
        winner_6 = "EM/GMM" if em_acc_6 > km_acc_6 else "K-means" if km_acc_6 > em_acc_6 else "Tie"
        print(f"{'Digit 6 Accuracy':<30} {em_acc_6:.4f}{'':<7} {km_acc_6:.4f}{'':<7} {winner_6:<10}")
        
        # Misclassification rates
        em_misclass_2 = em_results['misclass_rate_digit_2']
        km_misclass_2 = kmeans_results['misclass_rate_digit_2']
        winner_misclass_2 = "EM/GMM" if em_misclass_2 < km_misclass_2 else "K-means" if km_misclass_2 < em_misclass_2 else "Tie"
        print(f"{'Digit 2 Misclass Rate':<30} {em_misclass_2:.4f}{'':<7} {km_misclass_2:.4f}{'':<7} {winner_misclass_2:<10}")
        
        em_misclass_6 = em_results['misclass_rate_digit_6']
        km_misclass_6 = kmeans_results['misclass_rate_digit_6']
        winner_misclass_6 = "EM/GMM" if em_misclass_6 < km_misclass_6 else "K-means" if km_misclass_6 < em_misclass_6 else "Tie"
        print(f"{'Digit 6 Misclass Rate':<30} {em_misclass_6:.4f}{'':<7} {km_misclass_6:.4f}{'':<7} {winner_misclass_6:<10}")
        
        # Overall conclusion
        print(f"\n{'CONCLUSION:'}")
        if em_overall > km_overall:
            print(f"EM/GMM achieves better overall performance with {em_overall:.4f} vs {km_overall:.4f} accuracy")
            print(f"Improvement: {((em_overall - km_overall) * 100):.2f} percentage points")
        elif km_overall > em_overall:
            print(f"K-means achieves better overall performance with {km_overall:.4f} vs {em_overall:.4f} accuracy")  
            print(f"Improvement: {((km_overall - em_overall) * 100):.2f} percentage points")
        else:
            print(f"Both methods achieve similar performance: {em_overall:.4f} accuracy")



if __name__ == "__main__":
    # Clean usage with separate steps
    eo = EstimationOptimization()
    eo.load_data(digits=[2, 6])
    apply_PCA = eo.apply_pca(n_components=4)
    #run_EM = eo.run_EM()
    #EM_params_plots = eo.EM_params_plots()
    #EM_class = eo.EM_classification()
    run_KM = eo.run_KM()