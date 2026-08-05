import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.model_selection import cross_validate

# Set random seed for reproducibility
np.random.seed(6740)

# --- 1. Simulate the Data --- 
# 2084 of its pixels have a value of 0, while 416 pixels have a value of 1. 

# Image dimensions
img_dim = 50
p_pixels = img_dim * img_dim  # Total pixels, p = 2500

# Measurement dimensions
n_measurements = 1300

# Sparsity info
non_zero_pixels = 416
zero_pixels = p_pixels - non_zero_pixels

# Create the true sparse image vector 'x'
x_true = np.zeros(p_pixels)
# Randomly place the non-zero pixels
non_zero_indices = np.random.choice(p_pixels, non_zero_pixels, replace=False)
x_true[non_zero_indices] = 1

# Simulate A with random weights: N(0, 1)
A = np.random.randn(n_measurements, p_pixels)

# Simulate noise - 'epsilon': N(0, 25)
# Variance is 25, so standard deviation is sqrt(25) = 5
e_stdev = 5
epsilon = np.random.normal(0, e_stdev, n_measurements)

# Measurements: y = Ax + epsilon
y = A @ x_true + epsilon


# --- 2. Lasso with 10-Fold Cross-Validation ---

# Define the range of lambda values to test
# Use logarithmically spaced values from 0.0001 to 10
alphas = np.logspace(-4, 1, 100)

# LassoCV automatically performs cross-validation to find the best alpha (lambda)
# cv=10 specifies 10-fold cross-validation
print("Running Lasso with 10-fold cross-validation... ") 
lasso_cv = LassoCV(cv=10, alphas=alphas, random_state=6740, n_jobs=-1, verbose=0)
# n_jobs is for CPU processing; -1 uses all available cores for fastest computation

# Fit the model to the data
lasso_cv.fit(A, y)

# The best lambda (alpha) found by cross-validation
best_lambda = lasso_cv.alpha_
print(f"Best lambda found: {best_lambda:.4f}")

# Recovered x: represented by estimated coefficients from the fitted LASSO model
x_recovered = lasso_cv.coef_

# --- 3. Plot the Cross-Validation Error Curve ---

# Get the Cross Validation mean squared errors 
mean_cv_errors = np.mean(lasso_cv.mse_path_, axis=1) # lasso_cv.mse_path_ stores errors for each fold 
lambdas = lasso_cv.alphas_

plt.figure(figsize=(10, 6))
plt.plot(lambdas, mean_cv_errors, marker='o', linestyle='-')
plt.axvline(best_lambda, color='r', linestyle='--', label=f'Best λ = {best_lambda:.4f}')
plt.xscale('log') # Lambdas are often viewed on a log scale
plt.xlabel('λ (log scale)')
plt.ylabel('Mean Squared Error (MSE)')
plt.title('LASSO Cross-Validation Error Curve')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.gca().invert_xaxis() # Plotting from high to low lambda 
plt.show()


# --- 4. Show the Recovered Image ---

# Reshape the vectors into 50x50 images for plotting
original_img = x_true.reshape(50, 50)
recovered_img = x_recovered.reshape(50, 50)

# Create the plots
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot True Image
axes[0].imshow(original_img, cmap='gray', interpolation='nearest')
axes[0].set_title(f'Original Image 416 non-zero pixels)')
axes[0].axis('off')

# Plot Recovered Image
# Using thresholds to make the recovered image binary (as the original) - Any small positive value -> 1
recovered_binary = (recovered_img > 0.5).astype(int)
num_recovered_pixels = np.sum(recovered_binary)

axes[1].imshow(recovered_binary, cmap='gray', interpolation='nearest')
axes[1].set_title(f'Recovered Image (with λ={best_lambda:.4f})\n({num_recovered_pixels} non-zero pixels)')
axes[1].axis('off')

plt.suptitle('Image Reconstruction using LASSO', fontsize=16)
plt.show()


# == Ridge Regression with Cross-Validation == #
# --- 1. Run Ridge with 10-Fold Cross-Validation ---
# (data will be the same as the simulated above)

# Define a range of lambdas (alphas) to test, using log scale
ridge_lambdas = np.logspace(-2, 6, 200)
mean_ridge_cv_errors = []
print("Running Ridge Regression with 10-fold cross-validation...")
 
for alpha in ridge_lambdas: 
    model = Ridge(alpha=alpha)
    
    # Perform 10-fold cross-validation. 
    # mean squared error - 'neg_mean_squared_error' scorer.
    cv_results = cross_validate(model, A, y, cv=10, scoring='neg_mean_squared_error')
    
    # The scores are negative -> update to positive MSE
    mean_error = -np.mean(cv_results['test_score'])
    mean_ridge_cv_errors.append(mean_error)

print("CV finished.")

# --- 2. Plot the Cross-Validation Error Curve ---
 
mean_ridge_cv_errors = np.array(mean_ridge_cv_errors)

# Find the lambda that corresponds to the minimum error
best_lambda_index = np.argmin(mean_ridge_cv_errors)
best_ridge_lambda = ridge_lambdas[best_lambda_index]

plt.figure(figsize=(10, 6))
plt.plot(ridge_lambdas, mean_ridge_cv_errors, color='b', marker='.', linestyle='-')
plt.axvline(best_ridge_lambda, color='r', linestyle='--', label=f'Best λ = {best_ridge_lambda:.4f}')
plt.xscale('log')
plt.xlabel(' λ (log scale)')
plt.ylabel('Mean Squared Error (MSE)')
plt.title(f'Ridge Regression (with λ={best_ridge_lambda:.4f})')
plt.gca().invert_xaxis() # Plotting from high to low lambda 
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()


# --- 3. Reconstruct the Image ---
 
# Using Ridge CV to fit the final model
print("\nUsing RidgeCV to refit the final model...")
ridge_cv_final = RidgeCV(alphas=ridge_lambdas, cv=10).fit(A, y)

print(f"Best lambda by the manual 10-fold CV: {best_ridge_lambda:.4f}")
print(f"Best lambda by RidgeCV: {ridge_cv_final.alpha_:.4f}")
 
x_recovered_ridge = ridge_cv_final.coef_
recovered_image_ridge = x_recovered_ridge.reshape(50, 50)

# Create the plots
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Plot True Image
original_img = x_true.reshape(50, 50)
axes[0].imshow(original_img, cmap='gray', interpolation='nearest')
axes[0].set_title(f'Original Image 416 non-zero pixels)')
axes[0].axis('off')

# Plot Ridge Recovered Image
axes[1].imshow(recovered_image_ridge, cmap='gray', interpolation='nearest')
axes[1].set_title(f'Recovered Image (with λ={best_ridge_lambda:.4f})')
axes[1].axis('off')

plt.suptitle('Image Reconstruction using Ridge Regression', fontsize=16)
plt.show()
  