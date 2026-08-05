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

# Set the random seed for reproducible results as required
np.random.seed(6740)

# Define the distributions
# f0 = N(0, 1) with mean=0, variance=1
# f1 = N(0, 1.4) with mean=0, variance=1.4
sigma0_sq = 1.0
sigma1_sq = 1.4
sigma0 = np.sqrt(sigma0_sq)
sigma1 = np.sqrt(sigma1_sq)

# Generate the random samples 
samples_f0 = np.random.normal(0, sigma0, 100) # f0:100
samples_f1 = np.random.normal(0, sigma1, 50)  # f1:50

# Combine the samples into a single sequence
x = np.concatenate([samples_f0, samples_f1])

# --- Calculate the CUSUM Statistic ---

# Initialize the CUSUM statistic list
W0 = [0] * len(x)
t_samples = len(x)

# plug in formula:log(f1(x) / f0(x)) = log(σ0/σ1) + (1/2)[(x-μ0)²/σ0² - (x-μ1)²/σ1²]
# Pre-calculate constants for the log-likelihood ratio
# log(f1(x) / f0(x)) = log(σ0/σ1) + (1/2)[1/σ0² - 1/σ1²]x^2
term1_const = np.log(sigma0 / sigma1)
term2_const = 0.5 * (1/sigma0_sq - 1/sigma1_sq)

# Loop through the data to calculate the CUSUM value at each step
for t in range(1, t_samples):
    # Calculate the log-likelihood ratio for the current sample x[t-1]
    w_n = term1_const + term2_const * (x[t-1]**2)
    
    # Apply the recursive CUSUM formula
    W0[t] = max(0, W0[t-1] + w_n)

# --- Plot ---

plt.figure(figsize=(12, 7))
plt.plot(range(1, t_samples + 1), W0, marker='.', linestyle='-', label='W_t')
plt.axvline(x=101, color='r', linestyle='--', label='Actual Change Point (101)')
plt.axvline(x=132, color='b', linestyle='--', label='CUSUM Change Point (132)')
plt.title('CUSUM')
plt.xlabel('t')
plt.ylabel('Statistic')
plt.grid(True)
plt.legend()
plt.show()