import numpy as np
from sklearn.neighbors import KernelDensity
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class KDEDetector:
    def __init__(self, bandwidth=2.0, threshold_percentile=3, n_components=10):
        self.bandwidth = bandwidth
        self.threshold_percentile = threshold_percentile
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=self.n_components)
        self.kde = KernelDensity(kernel="gaussian", bandwidth=self.bandwidth)
        self.threshold = None

    def fit(self, X_train, y_train):
        print(f"Fitting optimized KDE (PCA={self.n_components})...")
        X_normal = X_train[y_train == 0][:10000]  # Use more samples if possible

        # 1. Scale the data (Crucial for PCA/KDE)
        X_scaled = self.scaler.fit_transform(X_normal)

        # 2. Reduce dimensions to capture the "essence" of benign traffic
        X_pca = self.pca.fit_transform(X_scaled)

        # 3. Fit KDE on the simplified data
        self.kde.fit(X_pca)

        # 4. Set threshold based on benign training scores
        scores = self.kde.score_samples(X_pca)
        self.threshold = np.percentile(scores, self.threshold_percentile)

        print(f"New Threshold: {self.threshold}")

    def predict(self, X):
        # Apply the same scaling and PCA transformation
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)

        density_scores = self.kde.score_samples(X_pca)
        preds = (density_scores < self.threshold).astype(int)

        return preds, density_scores