"""Tests for Wasserstein distance calculation module."""

import numpy as np
import pytest
from src.wasserstein import (
    wasserstein_distance_gaussian,
    find_closest_template,
    batch_wasserstein_distances
)


def test_wasserstein_distance_identical_gaussians():
    """Test that distance between identical Gaussians is zero."""
    mu = np.array([0.0, 0.0])
    sigma = np.eye(2)
    
    distance = wasserstein_distance_gaussian(mu, sigma, mu, sigma)
    
    assert distance < 1e-6, "Distance between identical Gaussians should be zero"


def test_wasserstein_distance_symmetry():
    """Test that Wasserstein distance is symmetric."""
    mu1 = np.array([0.0, 0.0])
    sigma1 = np.eye(2)
    
    mu2 = np.array([1.0, 1.0])
    sigma2 = 2 * np.eye(2)
    
    dist_12 = wasserstein_distance_gaussian(mu1, sigma1, mu2, sigma2)
    dist_21 = wasserstein_distance_gaussian(mu2, sigma2, mu1, sigma1)
    
    assert np.abs(dist_12 - dist_21) < 1e-6, "Wasserstein distance should be symmetric"


def test_wasserstein_distance_non_negative():
    """Test that Wasserstein distance is always non-negative."""
    np.random.seed(42)
    
    for _ in range(10):
        mu1 = np.random.randn(3)
        mu2 = np.random.randn(3)
        
        # Generate random positive definite matrices
        A1 = np.random.randn(3, 3)
        sigma1 = A1 @ A1.T + np.eye(3)
        
        A2 = np.random.randn(3, 3)
        sigma2 = A2 @ A2.T + np.eye(3)
        
        distance = wasserstein_distance_gaussian(mu1, sigma1, mu2, sigma2)
        
        assert distance >= 0, "Wasserstein distance must be non-negative"


def test_wasserstein_distance_mean_only_difference():
    """Test Wasserstein distance when only means differ."""
    mu1 = np.array([0.0, 0.0])
    mu2 = np.array([3.0, 4.0])  # Distance = 5
    sigma = np.eye(2)
    
    distance = wasserstein_distance_gaussian(mu1, sigma, mu2, sigma)
    
    # When covariances are equal, W2 = ||mu1 - mu2||_2
    expected_distance = np.linalg.norm(mu1 - mu2)
    
    assert np.abs(distance - expected_distance) < 1e-4, \
        f"Expected distance {expected_distance}, got {distance}"


def test_find_closest_template():
    """Test finding closest template."""
    # Component
    mu = np.array([0.5, 0.5])
    sigma = np.eye(2)
    
    # Templates
    template_means = np.array([
        [0.0, 0.0],
        [1.0, 1.0],
        [5.0, 5.0]
    ])
    template_covs = np.array([np.eye(2) for _ in range(3)])
    
    closest_idx, distance = find_closest_template(
        mu, sigma, template_means, template_covs
    )
    
    # Should be closest to template 0 or 1
    assert closest_idx in [0, 1], f"Expected closest template 0 or 1, got {closest_idx}"
    assert distance >= 0, "Distance must be non-negative"


def test_batch_wasserstein_distances():
    """Test batch computation of Wasserstein distances."""
    means1 = np.array([[0.0, 0.0], [1.0, 1.0]])
    covs1 = np.array([np.eye(2), np.eye(2)])
    
    means2 = np.array([[0.0, 0.0], [2.0, 2.0], [5.0, 5.0]])
    covs2 = np.array([np.eye(2), np.eye(2), np.eye(2)])
    
    distances = batch_wasserstein_distances(means1, covs1, means2, covs2)
    
    assert distances.shape == (2, 3), "Distance matrix shape should be (2, 3)"
    assert np.all(distances >= 0), "All distances must be non-negative"
    
    # Check diagonal-like elements (same means)
    assert distances[0, 0] < 1e-6, "Distance to identical Gaussian should be zero"


def test_wasserstein_triangle_inequality():
    """Test that Wasserstein distance satisfies triangle inequality (approximately)."""
    mu1 = np.array([0.0, 0.0])
    mu2 = np.array([1.0, 0.0])
    mu3 = np.array([2.0, 0.0])
    sigma = np.eye(2)
    
    d12 = wasserstein_distance_gaussian(mu1, sigma, mu2, sigma)
    d23 = wasserstein_distance_gaussian(mu2, sigma, mu3, sigma)
    d13 = wasserstein_distance_gaussian(mu1, sigma, mu3, sigma)
    
    # Triangle inequality: d13 <= d12 + d23
    assert d13 <= d12 + d23 + 1e-6, "Triangle inequality should hold"


def test_wasserstein_with_different_dimensions():
    """Test Wasserstein distance with different feature dimensions."""
    for d in [1, 2, 5, 10]:
        mu1 = np.zeros(d)
        mu2 = np.ones(d)
        sigma1 = np.eye(d)
        sigma2 = np.eye(d)
        
        distance = wasserstein_distance_gaussian(mu1, sigma1, mu2, sigma2)
        
        expected = np.sqrt(d)  # ||mu1 - mu2||_2
        assert np.abs(distance - expected) < 1e-4, \
            f"For dimension {d}, expected {expected}, got {distance}"
