"""
CUSUM Change Detection Problem
Given two distributions:
    f0 = N(0, 1)
    f1 = N(0, 1.4)
    
Derive and plot the CUSUM statistic for 150 randomly generated samples:
    - x_1, ..., x_100 from f0
    - x_101, ..., x_150 from f1
"""

import numpy as np
import matplotlib.pyplot as plt

# Set random seed 
np.random.seed(6740)

# Define the distributions
# f0 = N(0, 1) with mean=0, variance=1
# f1 = N(0, 1.4) with mean=0, variance=1.4

mu0 = 0
sigma0_sq = 1.0
sigma0 = np.sqrt(sigma0_sq)

mu1 = 0
sigma1_sq = 1.4
sigma1 = np.sqrt(sigma1_sq)

# Generate samples
n0 = 100  # samples from f0
n1 = 50   # samples from f1
n_total = n0 + n1

# Generate samples
x_f0 = np.random.normal(mu0, sigma0, n0)
x_f1 = np.random.normal(mu1, sigma1, n1)
samples = np.concatenate([x_f0, x_f1])

print("CUSUM Detection Statistic Derivation")
print("=" * 60)
print("\nGiven:")
print(f"  f0 = N({mu0}, {sigma0_sq})")
print(f"  f1 = N({mu1}, {sigma1_sq})")
print("\nThe log-likelihood ratio for each observation x_i is:")
print("  log(f1(x_i) / f0(x_i))")
print("\nFor Gaussian distributions:")
print("  log(f1(x) / f0(x)) = log(σ0/σ1) + (1/2)[(x-μ0)²/σ0² - (x-μ1)²/σ1²]") 
print("\n" + "=" * 60)

# Compute the log-likelihood ratio for each sample
def log_likelihood_ratio(x, mu0, sigma0_sq, mu1, sigma1_sq):
    """
    Compute log(f1(x) / f0(x)) for Gaussian distributions
    """
    # plug in formula:log(f1(x) / f0(x)) = log(σ0/σ1) + (1/2)[(x-μ0)²/σ0² - (x-μ1)²/σ1²]
    term1 = np.log(np.sqrt(sigma0_sq) / np.sqrt(sigma1_sq))
    term2 = 0.5 * ((x - mu0)**2 / sigma0_sq - (x - mu1)**2 / sigma1_sq)
    return term1 + term2

# Compute log-likelihood ratios
log_ratios = log_likelihood_ratio(samples, mu0, sigma0_sq, mu1, sigma1_sq)

# CUSUM statistic: cumulative sum of log-likelihood ratios
# each W_t term is dependent on previous W_(t-1) + log_ratio_t, reset to 0 if negative
cusum = np.zeros(n_total + 1)
for i in range(n_total):
    cusum[i + 1] = max(0, cusum[i] + log_ratios[i])

# Find where change is detected (first time CUSUM exceeds a threshold)
# Adjust threshold based on the problem - using a smaller threshold for this variance change
threshold = 3.0

change_pt = None
for i in range(len(cusum)):
    if cusum[i] >= threshold:
        change_pt = i
        break

# Plotting
plt.figure(figsize=(12, 6))

# Plot CUSUM statistic
plt.plot(range(n_total + 1), cusum, 'b-', linewidth=2, label='CUSUM Statistic')
plt.axhline(y=threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold (h={threshold})')
plt.axvline(x=n0, color='g', linestyle='--', linewidth=2, label=f'Change Detection (t={n0})')

plt.axvline(x=change_pt, color='orange', linestyle=':', linewidth=2, 
                label=f'Detection Point (t={change_pt})')
plt.plot(change_pt, cusum[change_pt], 'ro', markersize=10)

plt.xlabel('t', fontsize=12)
plt.ylabel('Statistic: W_t', fontsize=12)
plt.title('CUSUM', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the plot
#plt.savefig('/Users/chanryshuai/Documents/GATech/ISYE6740 CDA_ML1/Homeworks/ISYE6740_Fall_2025_HW5/cusum_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# Results
print("\n\nResults:")
print("=" * 60)
print(f"Total samples: {n_total}")
print(f"Samples from f0 (N(0,1)): {n0}")
print(f"Samples from f1 (N(0,1.4)): {n1}")
print(f"True change point: t = {n0}")
print(f"Threshold: h = {threshold}") 
print(f"Change point: t = {change_pt}")
print(f"Detection delay: {change_pt - n0} samples")
print(f"Maximum CUSUM value: {np.max(cusum):.4f}")
print("=" * 60)
 