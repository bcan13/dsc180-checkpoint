"""Fréchet distance in the supplied classifier's feature space (not Inception FID)."""
import torch


def gaussian(features):
    features = features.detach().double().cpu()
    if features.ndim != 2 or len(features) < 2 or not torch.isfinite(features).all():
        raise ValueError('Expected at least two finite feature vectors.')
    return features.mean(0), torch.cov(features.T)


def frechet(mu1, cov1, mu2, cov2):
    """Symmetric PSD square-root formulation; supports rank-deficient covariances."""
    eig, vec = torch.linalg.eigh((cov1 + cov1.T) / 2)
    root = (vec * eig.clamp_min(0).sqrt()) @ vec.T
    middle = root @ cov2 @ root
    cross = torch.linalg.eigvalsh((middle + middle.T) / 2).clamp_min(0).sqrt().sum()
    result = (mu1 - mu2).square().sum() + cov1.trace() + cov2.trace() - 2 * cross
    return max(0.0, float(result))
