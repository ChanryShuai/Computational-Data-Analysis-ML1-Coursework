from matplotlib.pylab import beta
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import KFold

def load_data():
	data = loadmat("data/data.mat")
	arr = np.asarray(data["data"], dtype=float)
	X, y = arr[:, :-1], arr[:, -1]
	# X shape (n_samples, p_features), y shape (n_samples,)
	return X, y


def lwlr_predict(x_predict, X_train, y_train, h):
	'''
	Predict the y-value for a single point x_predict using Locally Weighted Linear Regression.
	
	Args:
        x_predict (np.array): The point to predict, shape (n_features,).
        X_train (np.array): Training data features, shape (n_samples, n_features).
        y_train (np.array): Training data labels, shape (n_samples,).
        h (float): The bandwidth parameter.
        
    Returns:
        float: The predicted y-value.
	'''

	# X: Add a column of ones (intercept) to the left of X_train and x_predict
	X_mat = np.c_[np.ones(X_train.shape[0]), X_train] # X_mat shape: (m_samples, 1+ p_features)

    # W: Compute the weights using Gaussian kernel - using squared Euclidean distance
	# K_h(z) = 1/((sqrt(2pi)h)^p) * exp(-||z||^2 / (2h^2)) = normalization constant * exp(-||z||^2 / (2h^2))
	# The normalization constant can be ignored since we only need relative weights K_h(z) = C * W
	z = x_predict - X_train # z = x - x_i
	z_sq = np.sum(z**2, axis=1) # squared Euclidean norm: ||z||^2
	weights= np.exp(-z_sq / (2 * h ** 2))
	W = np.diag(weights) # W shape: (m, m)
	
	# Beta: calculate beta = (X^T W X)^(-1) X^T W y
	try:
		XtWX = X_mat.T @ W @ X_mat  # X^T W X - shape (n_features + 1, n_features + 1)
		XtWX_inv = np.linalg.inv(XtWX)  # (X^T W X)^(-1) - shape (n_features + 1, n_features + 1)
		XtWY = X_mat.T @ W @ y_train
		beta = XtWX_inv @ XtWY
	except np.linalg.LinAlgError:
		# In case of singular matrix (often due to very small h), return a neutral prediction like the mean of y_train
		return np.mean(y_train)
	
	# Predict y_predict = x_predict^T * beta
	# Add intercept term to x_predict
	x_predict = np.hstack([1, x_predict])  # shape: (n_features + 1,)
	y_predict = x_predict @ beta
	
	return y_predict

def cross_validation(X, y, h_values):
    '''
    Perform 5-fold cross-validation to find the best bandwidth h.
    
    Args:
        X (np.array): Features, shape (n_samples, n_features).
        y (np.array): Labels, shape (n_samples,).
        h_values (list of float): The bandwidth parameters to evaluate.
        n_folds (int): Number of folds for cross-validation.
    '''
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    avg_mse = []
	
    print(" Running 5 fold Cross-validating...")
    for h in h_values:
        fold_mse = []
        for train_index, val_index in kf.split(X):
            X_train_cv, X_val_cv = X[train_index], X[val_index]
            y_train_cv, y_val_cv = y[train_index], y[val_index]

            y_preds = np.array([lwlr_predict(x, X_train_cv, y_train_cv, h) for x in X_val_cv])
            mse = np.mean((y_val_cv - y_preds) ** 2)
            fold_mse.append(mse)
            
        avg_mse.append(np.mean(fold_mse))
    
    return np.array(avg_mse)

if __name__ == "__main__":
    X, y = load_data()
    
    # -- 4.1 Cross-Validation to find best bandwidth h --
    
    # Define bandwidth values to test
    h_values = np.logspace(-2, 1, 50)  # Bandwidth 50 values from 10^-2 to 10^1
    
    # Perform cross-validation to get the MSE for each h
    mse_scores = cross_validation(X, y, h_values)
    
    # Find the best h that minimizes the average MSE
    best_h_index = np.argmin(mse_scores)
    best_h = h_values[best_h_index]
    best_h_mse = mse_scores[best_h_index]
    
    print(f"Best bandwidth h: {best_h:.4f} with avg MSE: {best_h_mse:.4f}")
    
    # Plot the MSE vs bandwidth h curve
    plt.figure(figsize=(10, 6))
    plt.plot(h_values, mse_scores, marker='o', linestyle='-', label = 'Average MSE')
    plt.axvline(x=best_h, color='r', linestyle='--', label=f'Best h = {best_h:.4f} (MSE={best_h_mse:.4f})')
    plt.xscale('log')
    plt.xlabel('Bandwidth h')
    plt.ylabel('Average MSE')
    plt.title('5-Fold Cross-Validation for LWLR Bandwidth')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # -- 4.2 Prediction using x = -1.2 and best h --
    x_to_predict = -1.2
    y_pred = lwlr_predict(np.array([x_to_predict]), X, y, best_h)
    print(f"Predicted y at x = {x_to_predict} using best h = {best_h:.4f} is y = {y_pred:.4f}")
    
    # Plot the LWLR prediction curve
    # create a grid of x_values for plotting 
    x_curve = np.linspace(X.min(), X.max(), 200)
    y_curve = np.array([lwlr_predict(np.array([x]), X, y, best_h) for x in x_curve])
    
    plt.figure(figsize=(12, 7))
    plt.scatter(X, y, label='Training Data', color='lightblue', alpha=0.6)
    plt.plot(x_curve, y_curve, color='darkorange', linewidth=2, label='LWLR Prediction Curve (h={:.4f})'.format(best_h))
    
    # x_to_predict point
    plt.plot(x_to_predict, y_pred, 'r*', label=f'({x_to_predict}, {y_pred:.4f})', markersize=10)
    
    plt.title('LWLR Prediction with Optimal Bandwidth')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    plt.show()
    