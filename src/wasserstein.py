"""2-Wasserstein distance calculation for Gaussian distributions.

This module implements the 2-Wasserstein distance between multivariate Gaussian
distributions, which is used for regime template tracking.

The squared 2-Wasserstein distance between N(μ₁, Σ₁) and N(μ₂, Σ₂) is:
W₂² = ||μ₁ - μ₂||₂² + Tr(Σ₁ + Σ₂ - 2(Σ₂^(1/2) Σ₁ Σ₂^(1/2))^(1/2))

Reference: Paper methodology, Section on Regime Identity Tracking
"""

import numpy as np
from scipy.linalg import sqrtm
from typing import Tuple


def wasserstein_distance_gaussian(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    regularization: float = 1e-6
) -> float:
    """Compute 2-Wasserstein distance between two Gaussian distributions.
    
    Custom implementation as specified in the paper methodology.
    Uses scipy.linalg.sqrtm for matrix square root computation.
    
    Args:
        mu1: Mean vector of first Gaussian (d,)
        sigma1: Covariance matrix of first Gaussian (d, d)
        mu2: Mean vector of second Gaussian (d,)
        sigma2: Covariance matrix of second Gaussian (d, d)
        regularization: Small value added to diagonal for numerical stability
        
    Returns:
        2-Wasserstein distance (non-negative scalar)
    """
    # Regularize covariance matrices for numerical stability
    sigma1_reg = sigma1 + regularization * np.eye(len(mu1))
    sigma2_reg = sigma2 + regularization * np.eye(len(mu2))
    
    # Mean difference term: ||μ₁ - μ₂||₂²
    mean_diff = mu1 - mu2
    mean_term = np.dot(mean_diff, mean_diff)
    
    # Covariance term: Tr(Σ₁ + Σ₂ - 2(Σ₂^(1/2) Σ₁ Σ₂^(1/2))^(1/2))
    # Using scipy.linalg.sqrtm — Context7 confirmed
    
    # Compute Σ₂^(1/2)
    sqrt_sigma2 = sqrtm(sigma2_reg)
    
    # Handle complex results from sqrtm (should be real for positive definite matrices)
    if np.iscomplexobj(sqrt_sigma2):
        sqrt_sigma2 = np.real(sqrt_sigma2)
    
    # Compute Σ₂^(1/2) Σ₁ Σ₂^(1/2)
    product = sqrt_sigma2 @ sigma1_reg @ sqrt_sigma2
    
    # Compute (Σ₂^(1/2) Σ₁ Σ₂^(1/2))^(1/2)
    sqrt_product = sqrtm(product)
    
    if np.iscomplexobj(sqrt_product):
        sqrt_product = np.real(sqrt_product)
    
    # Covariance term
    cov_term = np.trace(sigma1_reg) + np.trace(sigma2_reg) - 2 * np.trace(sqrt_product)
    
    # Total squared distance
    w2_squared = mean_term + cov_term
    
    # Ensure non-negative (numerical errors might make it slightly negative)
    w2_squared = max(0.0, w2_squared)
    
    # Return distance (not squared)
    return np.sqrt(w2_squared)


def find_closest_template(
    mu: np.ndarray,
    sigma: np.ndarray,
    template_means: np.ndarray,
    template_covs: np.ndarray,
    regularization: float = 1e-6
) -> Tuple[int, float]:
    """Find the closest template to a given Gaussian component.
    
    Uses 2-Wasserstein distance to find the template that minimizes
    the distance to the given component.
    
    Args:
        mu: Mean vector of component (d,)
        sigma: Covariance matrix of component (d, d)
        template_means: Array of template means (G, d)
        template_covs: Array of template covariances (G, d, d)
        regularization: Regularization for numerical stability
        
    Returns:
        Tuple of (closest_template_index, distance)
    """
    n_templates = len(template_means)
    distances = np.zeros(n_templates)
    
    for g in range(n_templates):
        distances[g] = wasserstein_distance_gaussian(
            mu, sigma,
            template_means[g], template_covs[g],
            regularization=regularization
        )
    
    closest_idx = np.argmin(distances)
    return closest_idx, distances[closest_idx]


def batch_wasserstein_distances(
    means1: np.ndarray,
    covs1: np.ndarray,
    means2: np.ndarray,
    covs2: np.ndarray,
    regularization: float = 1e-6
) -> np.ndarray:
    """Compute pairwise Wasserstein distances between two sets of Gaussians.
    
    Args:
        means1: Array of means for first set (N1, d)
        covs1: Array of covariances for first set (N1, d, d)
        means2: Array of means for second set (N2, d)
        covs2: Array of covariances for second set (N2, d, d)
        regularization: Regularization for numerical stability
        
    Returns:
        Distance matrix (N1, N2)
    """
    n1 = len(means1)
    n2 = len(means2)
    distances = np.zeros((n1, n2))
    
    for i in range(n1):
        for j in range(n2):
            distances[i, j] = wasserstein_distance_gaussian(
                means1[i], covs1[i],
                means2[j], covs2[j],
                regularization=regularization
            )
    
    return distances
