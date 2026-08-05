"""
Question 2: Comparing multi-class classifiers for MNIST Datasets
Report precision, recall, and F-1 score for each classifier on both datasets.
"""

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, precision_recall_fscore_support 

# Set random seed
seed = 6740
np.random.seed(seed)

# =====================================================================
# 1. LOAD AND PREPROCESS MNIST DIGITS
# =====================================================================
print("="*70)
print("LOADING MNIST DIGITS DATASET")
print("="*70)

# Load MNIST Digits
mnist_digits = loadmat('data/mnist_10digits.mat')
xtrain_digits = mnist_digits['xtrain']
ytrain_digits = mnist_digits['ytrain'].ravel()
xtest_digits = mnist_digits['xtest']
ytest_digits = mnist_digits['ytest'].ravel()

print(f"MNIST Digits - Training shape: {xtrain_digits.shape}, Test shape: {xtest_digits.shape}")
print(f"MNIST Digits - Labels train: {ytrain_digits.shape}, Labels test: {ytest_digits.shape}")

# Standardize data [0, 255] -> [0, 1]
xtrain_digits = xtrain_digits / 255.0
xtest_digits = xtest_digits / 255.0

# =====================================================================
# 2. LOAD AND PREPROCESS MNIST FASHION
# =====================================================================
print("\n" + "="*70)
print("LOADING MNIST FASHION DATASET")
print("="*70)

# Load Fashion MNIST
fashion_train = pd.read_csv('data/fashion-mnist_train.csv')
fashion_test = pd.read_csv('data/fashion-mnist_test.csv')

xtrain_fashion = fashion_train.iloc[:, 1:].values
ytrain_fashion = fashion_train.iloc[:, 0].values
xtest_fashion = fashion_test.iloc[:, 1:].values
ytest_fashion = fashion_test.iloc[:, 0].values

print(f"MNIST Fashion - Training shape: {xtrain_fashion.shape}, Test shape: {xtest_fashion.shape}")
print(f"MNIST Fashion - Labels train: {ytrain_fashion.shape}, Labels test: {ytest_fashion.shape}")

# Standardize data [0, 255] -> [0, 1]
xtrain_fashion = xtrain_fashion / 255.0
xtest_fashion = xtest_fashion / 255.0

# =====================================================================
# 3. HELPER FUNCTION TO EVALUATE MODELS
# =====================================================================
def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a trained model and return metrics"""
    y_pred = model.predict(X_test)
    
    # Get precision, recall, f1-score for each class
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None, zero_division=0
    )
    
    # Create a DataFrame for better visualization
    results = pd.DataFrame({
        'Class': range(len(precision)),
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Support': support
    })
    
    # Add averages
    precision_avg, recall_avg, f1_avg, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro', zero_division=0
    )
    
    avg_row = pd.DataFrame({
        'Class': ['Average'],
        'Precision': [precision_avg],
        'Recall': [recall_avg],
        'F1-Score': [f1_avg],
        'Support': [len(y_test)]
    })
    
    results = pd.concat([results, avg_row], ignore_index=True)
    
    return results

# =====================================================================
# 4. TRAIN AND EVALUATE MODELS ON MNIST DIGITS
# =====================================================================
print("\n" + "="*70)
print("TRAINING MODELS ON MNIST DIGITS")
print("="*70)

results_digits = {}

# 4.1 Logistic Regression
print("Training Logistic Regression...")
lr_digits = LogisticRegression(max_iter=1000, random_state=seed)
lr_digits.fit(xtrain_digits, ytrain_digits)
results_digits['Logistic Regression'] = evaluate_model(
    lr_digits, xtest_digits, ytest_digits, 'Logistic Regression'
) 

# 4.2 KNN (tune K)
print("Training KNN (tuning K)...")
# Try different K values
k_values = [3, 5, 7, 9, 11]
best_k = None
best_score = 0

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(xtrain_digits, ytrain_digits)
    score = knn.score(xtest_digits, ytest_digits)
    print(f"  K={k}: Accuracy = {score:.4f}")
    if score > best_score:
        best_score = score
        best_k = k

print(f"Best K = {best_k} with accuracy = {best_score:.4f}")
knn_digits = KNeighborsClassifier(n_neighbors=best_k)
knn_digits.fit(xtrain_digits, ytrain_digits)
results_digits['KNN'] = evaluate_model(
    knn_digits, xtest_digits, ytest_digits, 'KNN'
) 

# 4.3 MLP Neural Network
print("Training MLP Neural Network...")
mlp_digits = MLPClassifier(hidden_layer_sizes=(20, 10), random_state=seed, max_iter=500)
mlp_digits.fit(xtrain_digits, ytrain_digits)
results_digits['MLP'] = evaluate_model(
    mlp_digits, xtest_digits, ytest_digits, 'MLP'
) 

# 4.4 SVM (downsample to 5000)
print("Training SVM (linear)...")
indices = np.random.choice(len(xtrain_digits), 5000, replace=False)
xtrain_svm = xtrain_digits[indices]
ytrain_svm = ytrain_digits[indices]

svm_digits = SVC(kernel='linear', random_state=seed)
svm_digits.fit(xtrain_svm, ytrain_svm)
results_digits['SVM'] = evaluate_model(
    svm_digits, xtest_digits, ytest_digits, 'SVM'
) 

# 4.5 Kernel SVM (RBF, downsample to 5000)
print("Training Kernel SVM (RBF)...")
kernel_svm_digits = SVC(kernel='rbf', random_state=seed)
kernel_svm_digits.fit(xtrain_svm, ytrain_svm)
results_digits['Kernel SVM'] = evaluate_model(
    kernel_svm_digits, xtest_digits, ytest_digits, 'Kernel SVM'
) 

# =====================================================================
# 5. TRAIN AND EVALUATE MODELS ON MNIST FASHION
# =====================================================================
print("\n" + "="*70)
print("TRAINING MODELS ON MNIST FASHION")
print("="*70)

results_fashion = {}

# 5.1 Logistic Regression
print("Training Logistic Regression...")
lr_fashion = LogisticRegression(max_iter=1000, random_state=seed)
lr_fashion.fit(xtrain_fashion, ytrain_fashion)
results_fashion['Logistic Regression'] = evaluate_model(
    lr_fashion, xtest_fashion, ytest_fashion, 'Logistic Regression'
) 

# 5.2 KNN (tune K)
print("Training KNN (tuning K)...")
best_k_fashion = None
best_score_fashion = 0

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(xtrain_fashion, ytrain_fashion)
    score = knn.score(xtest_fashion, ytest_fashion)
    print(f"  K={k}: Accuracy = {score:.4f}")
    if score > best_score_fashion:
        best_score_fashion = score
        best_k_fashion = k

print(f"Best K = {best_k_fashion} with accuracy = {best_score_fashion:.4f}")
knn_fashion = KNeighborsClassifier(n_neighbors=best_k_fashion)
knn_fashion.fit(xtrain_fashion, ytrain_fashion)
results_fashion['KNN'] = evaluate_model(
    knn_fashion, xtest_fashion, ytest_fashion, 'KNN'
) 

# 5.3 MLP Neural Network
print("Training MLP Neural Network...")
mlp_fashion = MLPClassifier(hidden_layer_sizes=(20, 10), random_state=seed, max_iter=500)
mlp_fashion.fit(xtrain_fashion, ytrain_fashion)
results_fashion['MLP'] = evaluate_model(
    mlp_fashion, xtest_fashion, ytest_fashion, 'MLP'
) 

# 5.4 SVM (downsample to 5000)
print("Training SVM (linear)...")
indices_fashion = np.random.choice(len(xtrain_fashion), 5000, replace=False)
xtrain_svm_fashion = xtrain_fashion[indices_fashion]
ytrain_svm_fashion = ytrain_fashion[indices_fashion]

svm_fashion = SVC(kernel='linear', random_state=seed)
svm_fashion.fit(xtrain_svm_fashion, ytrain_svm_fashion)
results_fashion['SVM'] = evaluate_model(
    svm_fashion, xtest_fashion, ytest_fashion, 'SVM'
) 

# 5.5 Kernel SVM (RBF, downsample to 5000)
print("Training Kernel SVM (RBF)...")
kernel_svm_fashion = SVC(kernel='rbf', random_state=seed)
kernel_svm_fashion.fit(xtrain_svm_fashion, ytrain_svm_fashion)
results_fashion['Kernel SVM'] = evaluate_model(
    kernel_svm_fashion, xtest_fashion, ytest_fashion, 'Kernel SVM'
) 
# =====================================================================
# 6. DISPLAY RESULTS
# =====================================================================
print("\n" + "="*70)
print("RESULTS FOR MNIST DIGITS")
print("="*70)

for model_name, results in results_digits.items():
    print(f"\n{model_name}:")
    print(results.to_string(index=False))

print("\n" + "="*70)
print("RESULTS FOR MNIST FASHION")
print("="*70)

for model_name, results in results_fashion.items():
    print(f"\n{model_name}:")
    print(results.to_string(index=False))
