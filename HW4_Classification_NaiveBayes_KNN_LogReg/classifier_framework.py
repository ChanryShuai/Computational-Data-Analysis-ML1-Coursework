"""
Comprehensive Classifier Comparison Framework
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


class ClassifierComparison:
    def __init__(self):

        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # PCA 2D data
        self.X_train_pca = None
        self.X_test_pca = None
        self.pca = None 
        self.results = {}
    
    def load_data(self, filepath='data/marriage.csv'): 

        data = pd.read_csv(filepath, header=None)

        self.X = data.iloc[:, :-1].values #features
        self.y = data.iloc[:, -1].values #labels

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )

        print(f"Data loaded: {self.X.shape[0]} samples, {self.X.shape[1]} features")
        print(f"Train: {self.X_train.shape[0]}, Test: {self.X_test.shape[0]}")
        print("=" * 70)

        return self
    
    def apply_pca(self, n_components=2): 

        self.pca = PCA(n_components=2, random_state=68)
        self.X_train_pca = self.pca.fit_transform(self.X_train)
        self.X_test_pca = self.pca.transform(self.X_test)

        print(f"PCA applied: {self.X_train.shape[1]}D -> {n_components}D")
        print(f"Explained variance: {self.pca.explained_variance_ratio_.sum():.4f}")
        print("=" * 70)

        return self
    
    def naive_bayes(self, use_pca=False):
        np.random.seed(76)

        X_train = self.X_train_pca if use_pca else self.X_train
        X_test = self.X_test_pca if use_pca else self.X_test

        model = GaussianNB(var_smoothing=1e-3) # avoid zero variance issue
        model.fit(X_train, self.y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(self.y_test, y_pred)
        key = 'Naive Bayes (PCA)' if use_pca else 'Naive Bayes'

        print(f"{key} Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        cm = confusion_matrix(self.y_test, y_pred)
        print("\nConfusion Matrix:")
        print(f"                 Predicted")
        print(f"                 0    1")
        print(f"Actual    0    {cm[0, 0]:3d}  {cm[0, 1]:3d}")
        print(f"          1    {cm[1, 0]:3d}  {cm[1, 1]:3d}") 
 
        print("=" * 70)

        self.results[key] = {'model': model, 'predictions': y_pred, 'accuracy': accuracy, 'use_pca': use_pca, 'confusion_matrix': cm}

        return self.results[key]
    
    def logistic_regression(self, use_pca=False): 

        X_train = self.X_train_pca if use_pca else self.X_train
        X_test = self.X_test_pca if use_pca else self.X_test

        model = LogisticRegression(max_iter=1000, random_state=479)
        model.fit(X_train, self.y_train)
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(self.y_test, y_pred)
        key = 'Logistic Regression (PCA)' if use_pca else 'Logistic Regression'

        print(f" {key} Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        cm = confusion_matrix(self.y_test, y_pred)
        print("\nConfusion Matrix:")
        print(f"                 Predicted")
        print(f"                 0    1")
        print(f"Actual    0    {cm[0, 0]:3d}  {cm[0, 1]:3d}")
        print(f"          1    {cm[1, 0]:3d}  {cm[1, 1]:3d}") 
 
        print("=" * 70)

        self.results[key] = {'model': model, 'predictions': y_pred, 'accuracy': accuracy, 'use_pca': use_pca, 'confusion_matrix': cm}

        return self.results[key]
    
    def knn(self, use_pca=False, n_neighbors=5):
        np.random.seed(26)

        X_train = self.X_train_pca if use_pca else self.X_train
        X_test = self.X_test_pca if use_pca else self.X_test

        model = KNeighborsClassifier(n_neighbors=n_neighbors)
        model.fit(X_train, self.y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(self.y_test, y_pred)
        key = 'KNN (PCA)' if use_pca else 'KNN'

        print(f" {key} Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        cm = confusion_matrix(self.y_test, y_pred)
        print(f"\n Confusion Matrix:")
        print(f"                 Predicted")
        print(f"                 0    1")
        print(f"Actual    0    {cm[0, 0]:3d}  {cm[0, 1]:3d}")
        print(f"          1    {cm[1, 0]:3d}  {cm[1, 1]:3d}")  

        print("=" * 70)

        self.results[key] = {'model': model, 'predictions': y_pred, 'accuracy': accuracy, 'use_pca': use_pca, 'confusion_matrix': cm}

        return self.results[key]
    
    def plot_PCA_models(self, figsize=(15, 5)):
        
        pca_classifiers = [name for name, res in self.results.items() if res['use_pca']] 
        fig, axes = plt.subplots(1, 3, figsize=figsize) 
        
        h = 0.02
        x_min, x_max = self.X_train_pca[:, 0].min() - 1, self.X_train_pca[:, 0].max() + 1
        y_min, y_max = self.X_train_pca[:, 1].min() - 1, self.X_train_pca[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        
        for idx, classifier_name in enumerate(pca_classifiers):
            ax = axes[idx]
            result = self.results[classifier_name]
            model = result['model']
            Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            
            ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
            ax.scatter(self.X_train_pca[:, 0], self.X_train_pca[:, 1], c=self.y_train, cmap='RdYlBu', edgecolors='k', s=30, alpha=0.6, label='Train')
            ax.scatter(self.X_test_pca[:, 0], self.X_test_pca[:, 1], c=self.y_test, cmap='RdYlBu', edgecolors='k', s=60, alpha=0.9, marker='^', label='Test')
            ax.set_title(f'{classifier_name}\nAcc: {result["accuracy"]:.4f}', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


if __name__ == "__main__":
    cc = ClassifierComparison()
    cc.load_data()

    cc.naive_bayes()
    cc.logistic_regression()
    cc.knn()

    cc.apply_pca(2)
    cc.naive_bayes(use_pca=True)
    cc.logistic_regression(use_pca=True)
    cc.knn(use_pca=True)
    #fig = cc.plot_PCA_models()

    plt.show()
