"""Small heads, including the design's factorized linear probe and corrected residual score."""
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from scipy.special import softmax


class LowRankProbe(ClassifierMixin, BaseEstimator):
    def __init__(self, rank=4, steps=100, seed=42):
        self.rank, self.steps, self.seed = rank, steps, seed

    def fit(self, x, y):
        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        direction = x[y == self.classes_[1]].mean(0) - x[y == self.classes_[0]].mean(0)
        centered = x - np.stack([x[y == label].mean(0) for label in y])
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        basis = vt[:self.rank].T.copy()
        basis[:, 0] = direction / max(np.linalg.norm(direction), 1e-12)
        basis, _ = np.linalg.qr(basis)
        u = torch.nn.Parameter(torch.tensor(basis, dtype=torch.float32))
        v = torch.nn.Parameter(torch.randn(self.rank, k) * .02)
        b = torch.nn.Parameter(torch.zeros(k))
        optimizer = torch.optim.AdamW([u, v, b], lr=.03, weight_decay=.01)
        features, labels = torch.tensor(x), torch.tensor(y, dtype=torch.long)
        for _ in range(self.steps):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(features @ u @ v + b, labels)
            loss.backward()
            optimizer.step()
        self.coef_ = (u @ v).detach().numpy()
        self.intercept_ = b.detach().numpy()
        return self

    def predict_proba(self, x):
        return softmax(x @ self.coef_ + self.intercept_, axis=1)


class ResidualOOD:
    def __init__(self, components=4):
        self.components = components

    def fit(self, x):
        self.pca = PCA(n_components=self.components, svd_solver="full").fit(x)
        return self

    def score(self, x):
        centered = x - self.pca.mean_
        q = self.pca.components_.T
        return np.linalg.norm(centered - (centered @ q) @ q.T, axis=1)
